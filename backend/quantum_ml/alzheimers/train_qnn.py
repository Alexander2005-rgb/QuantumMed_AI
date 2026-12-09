"""Phase 3.3: PennyLane QNN on the exact saved QSVM subsets, validation only."""
import argparse
import json
import sys
import time
import random
import platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from backend.ml.alzheimers.train_classical import calculate_metrics, sha256, save_json, save_plot, SEED, THRESHOLD
if __package__:
    from .train_vqc import load_matched, read_json, CONFIGS, SIZES, FEATURES
    from .qnn_model import AlzheimersQNN, parameter_count, verify_gradients
else:
    from train_vqc import load_matched, read_json, CONFIGS, SIZES, FEATURES
    from qnn_model import AlzheimersQNN, parameter_count, verify_gradients

EPOCHS, PATIENCE, BATCH_SIZE, LR, CPU_THREADS = 50, 10, 16, .01, 2
MODEL = 'pennylane_qnn'


def load_comparison(root):
    """Reuse Phase 3.2's full QSVM provenance and prediction checks; add VQC."""
    result = load_matched(root)
    for config in CONFIGS:
        subsets, provenance, rows, scores = result[config]
        base = root/'research/results/alzheimers/vqc'/config
        meta = read_json(base/'experiment_metadata.json')
        if (meta['configuration'] != config or any(meta[k] != v for k,v in provenance.items())
            or meta['feature_columns'] != FEATURES or meta['test_set_used'] is not False
            or meta['matched_qsvm_subsets'] is not True or meta['threshold'] != THRESHOLD
            or meta['seed'] != SEED or meta['train_samples'] != SIZES['train']
            or meta['validation_samples'] != SIZES['validation']):
            raise RuntimeError(f'VQC provenance mismatch: {config}')
        metric_path = base/'validation_metrics.json'
        pred_path = base/'validation_predictions.csv'
        model_path = root/'artifacts/alzheimers/quantum_models'/config/'alzheimers_vqc.joblib'
        for path,key in [(metric_path,'metrics_sha256'),(pred_path,'predictions_sha256'),
                         (model_path,'model_sha256'),(base/'training_history.csv','history_sha256')]:
            if sha256(path) != meta[key]:
                raise RuntimeError(f'VQC integrity failed: {path}')
        row = read_json(metric_path)
        if (row['configuration'] != config or row['model'] != 'vqc' or row['test_set_used'] is not False
            or row['threshold'] != THRESHOLD or row['feature_count'] != 4
            or row['model_sha256'] != meta['model_sha256'] or row['predictions_sha256'] != meta['predictions_sha256']
            or row['train_samples'] != SIZES['train'] or row['validation_samples'] != SIZES['validation']):
            raise RuntimeError('VQC metrics metadata mismatch')
        _, actual, ids, pos = subsets['validation']
        pred = pd.read_csv(pred_path)
        p = pred['positive_probability'].to_numpy(dtype=float)
        if (not np.array_equal(pred['actual'],actual) or not np.array_equal(pred['source_row_index'],ids)
            or not np.array_equal(pred['partition_row_index'],pos) or not np.isfinite(p).all()
            or np.any(p<0) or np.any(p>1) or not np.array_equal(pred['predicted'],(p>=THRESHOLD).astype(int))):
            raise RuntimeError('VQC validation alignment failed')
        for key,value in calculate_metrics(actual,p).items():
            if not np.isclose(row[key],value,atol=1e-8,rtol=0):
                raise RuntimeError(f'VQC metric mismatch: {key}')
        provenance.update(vqc_experiment_metadata_sha256=sha256(base/'experiment_metadata.json'),
                          vqc_metrics_sha256=sha256(metric_path),vqc_predictions_sha256=sha256(pred_path),
                          vqc_model_sha256=sha256(model_path))
        rows.append(row); scores['vqc']=p
    return result


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def loader(X,y,training):
    ds=TensorDataset(torch.as_tensor(X,dtype=torch.float32),torch.as_tensor(y,dtype=torch.float32))
    return DataLoader(ds,batch_size=BATCH_SIZE,shuffle=training,num_workers=0,
                      generator=torch.Generator().manual_seed(SEED))


def epoch_pass(model,batches,criterion,optimizer=None):
    training=optimizer is not None
    model.train(training)
    loss_sum=0.; count=0; labels=[]; probabilities=[]
    with torch.set_grad_enabled(training):
        for x,y in batches:
            if training: optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,y)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            if training:
                loss.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise RuntimeError('Invalid training gradient')
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in model.parameters()):
                    raise RuntimeError('Non-finite model weights')
            loss_sum+=float(loss.detach())*len(y); count+=len(y)
            probabilities.append(torch.sigmoid(logits.detach()).numpy()); labels.append(y.numpy())
    return loss_sum/count,np.concatenate(probabilities).astype(float),np.concatenate(labels).astype(int)


@torch.no_grad()
def predict_batches(model,X):
    model.eval()
    return np.concatenate([model.predict_proba(b).numpy() for b in torch.as_tensor(X,dtype=torch.float32).split(BATCH_SIZE)]).astype(float)


def run_configuration(root,config,loaded,epochs=EPOCHS):
    import pennylane as qml
    subsets,provenance,rows,scores=loaded
    rows=list(rows); scores=dict(scores)
    X,y,_,_=subsets['train']; V,actual,ids,pos=subsets['validation']
    out=root/'research/results/alzheimers/qnn'/config
    art=root/'artifacts/alzheimers/quantum_models'/config
    for d in [out,out/'figures',art]: d.mkdir(parents=True,exist_ok=True)
    seed_all(SEED)
    model=AlzheimersQNN()
    gradients=verify_gradients(model)
    # Reset seed and initialise again so the smoke check does not affect training.
    seed_all(SEED); model=AlzheimersQNN()
    if parameter_count(model)!=29 or parameter_count(model.quantum_layer)!=24:
        raise RuntimeError('Unexpected parameter count')
    train=loader(X,y,True); val=loader(V,actual,False)
    criterion=nn.BCEWithLogitsLoss(); optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    path=art/'alzheimers_qnn_best.pth'
    best=float('inf'); best_epoch=0; stale=0; history=[]
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        t=time.perf_counter()
        tl,tp,ty=epoch_pass(model,train,criterion,optimizer)
        vl,vp,vy=epoch_pass(model,val,criterion)
        if not np.array_equal(vy,actual): raise RuntimeError('Validation order changed')
        auc=float(roc_auc_score(vy,vp))
        history.append(dict(epoch=epoch,train_loss=tl,validation_loss=vl,
            train_accuracy=float(np.mean((tp>=THRESHOLD)==ty)),validation_accuracy=float(np.mean((vp>=THRESHOLD)==vy)),
            validation_roc_auc=auc,epoch_time_seconds=time.perf_counter()-t))
        print(f'{config} | epoch {epoch}/{epochs} | train={tl:.5f} | val={vl:.5f} | AUC={auc:.4f}',flush=True)
        if vl<best:
            best=vl; best_epoch=epoch; stale=0
            torch.save(dict(model_name=MODEL,configuration=config,model_state_dict=model.state_dict(),
                num_qubits=4,num_layers=2,feature_columns=FEATURES,best_epoch=epoch,validation_loss=vl,
                quantum_parameters=24,total_parameters=29,classification_threshold=THRESHOLD,seed=SEED,
                **provenance,pennylane_version=str(qml.__version__),torch_version=str(torch.__version__),research_only=True),path)
        else:
            stale+=1
            if stale>=PATIENCE:
                print(f'Early stopping at epoch {epoch}; best epoch {best_epoch}'); break
    training_seconds=time.perf_counter()-start
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    restored=AlzheimersQNN(); restored.load_state_dict(checkpoint['model_state_dict'],strict=True)
    model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    start=time.perf_counter(); vl,p,vy=epoch_pass(restored,val,criterion); evaluation_seconds=time.perf_counter()-start
    np.testing.assert_allclose(p,predict_batches(model,V),atol=1e-6,rtol=0)
    if not np.array_equal(vy,actual) or not np.isclose(vl,best,atol=1e-6,rtol=1e-6):
        raise RuntimeError('Best checkpoint reproduction failed')
    if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1): raise RuntimeError('Invalid probabilities')
    times=[]
    for _ in range(3):
        start=time.perf_counter(); predict_batches(restored,V); times.append(time.perf_counter()-start)
    inference=float(np.median(times)); predicted=(p>=THRESHOLD).astype(int)
    pred_path=out/'validation_predictions.csv'; hist_path=out/'training_history.csv'; metric_path=out/'validation_metrics.json'
    pd.DataFrame({'partition_row_index':pos,'source_row_index':ids,'actual':actual,'predicted':predicted,'positive_probability':p}).to_csv(pred_path,index=False)
    hist=pd.DataFrame(history); hist.to_csv(hist_path,index=False)
    row=calculate_metrics(actual,p)
    row.update(configuration=config,model=MODEL,seed=SEED,threshold=THRESHOLD,feature_count=4,num_qubits=4,
        quantum_parameters=24,total_parameters=29,trainable_parameters=29,best_epoch=best_epoch,epochs_completed=len(hist),
        validation_loss=vl,train_samples=len(X),validation_samples=len(V),device='cpu',training_time_seconds=training_seconds,
        validation_evaluation_seconds=evaluation_seconds,inference_time_seconds=inference,inference_ms_per_sample=1000*inference/len(V),
        model_sha256=sha256(path),predictions_sha256=sha256(pred_path),test_set_used=False,research_only=True)
    save_json(row,metric_path)
    rows.append(row); scores[MODEL]=p
    frame=pd.DataFrame(rows).sort_values('roc_auc',ascending=False); frame.to_csv(out/'model_comparison.csv',index=False)
    for metric in ['loss','accuracy']:
        fig,ax=plt.subplots(figsize=(8,5)); ax.plot(hist.epoch,hist['train_'+metric],label='Training'); ax.plot(hist.epoch,hist['validation_'+metric],label='Validation')
        ax.axvline(best_epoch,linestyle='--',label='Best checkpoint'); ax.set(xlabel='Epoch',ylabel=metric,title=config); ax.legend(); save_plot(fig,out/'figures'/f'training_{metric}.png')
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(hist.epoch,hist.validation_roc_auc); ax.axvline(best_epoch,linestyle='--'); ax.set(xlabel='Epoch',ylabel='Validation ROC-AUC',title=config); save_plot(fig,out/'figures/validation_roc_auc.png')
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(actual,predicted,labels=[0,1],ax=ax,colorbar=False); ax.set_title(config+' QNN'); save_plot(fig,out/'figures/confusion_matrix.png')
    for curve in ['roc','precision_recall']:
        fig,ax=plt.subplots(figsize=(8,5))
        for name,prob in scores.items():
            m=calculate_metrics(actual,prob)
            if curve=='roc': x,z,_=roc_curve(actual,prob); label=f"{name} (AUC={m['roc_auc']:.3f})"
            else: z,x,_=precision_recall_curve(actual,prob); label=f"{name} (AP={m['average_precision']:.3f})"
            ax.plot(x,z,label=label)
        if curve=='roc': ax.plot([0,1],[0,1],'--',label='Chance'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else: ax.axhline(actual.mean(),linestyle='--',label='Positive prevalence'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.set_title(config+' matched validation'); ax.legend(fontsize=8); save_plot(fig,out/'figures'/f'{curve}_comparison.png')
    fig,ax=plt.subplots(figsize=(10,5)); frame.set_index('model')[['accuracy','balanced_accuracy','f1_score','roc_auc']].T.plot.bar(ax=ax,rot=15); ax.set(ylim=(0,1.05),ylabel='Validation score',title=config); save_plot(fig,out/'figures/metric_comparison.png')
    (out/'circuit.txt').write_text(str(qml.draw(restored.quantum_layer.qnode)(torch.zeros(4),restored.quantum_layer.weights)),encoding='utf-8')
    save_json(dict(configuration=config,**provenance,feature_columns=FEATURES,num_qubits=4,num_layers=2,
        device='cpu',quantum_device='default.qubit',shots=None,interface='torch',diff_method='backprop',
        optimizer='Adam',learning_rate=LR,batch_size=BATCH_SIZE,max_epochs=epochs,patience=PATIENCE,seed=SEED,
        threshold=THRESHOLD,quantum_parameters=24,total_parameters=29,train_samples=len(X),validation_samples=len(V),
        matched_qsvm_subsets=True,gradient_norms=gradients,best_epoch=best_epoch,model_sha256=sha256(path),
        predictions_sha256=sha256(pred_path),history_sha256=sha256(hist_path),metrics_sha256=sha256(metric_path),
        cpu_threads=CPU_THREADS,platform=platform.platform(),versions={n:version(n) for n in ['pennylane','torch','numpy','pandas','scikit-learn','scipy']},
        source_hashes={n:sha256(Path(__file__).with_name(n+'.py')) for n in ['qnn_model','train_qnn','train_vqc','train_qsvm','vqc_model','qsvm_model']},
        timing_note='Median of three warmed full validation prediction calls; batch throughput, not single-record latency. Training includes validation and checkpoint writes.',
        test_set_used=False,research_only=True),out/'experiment_metadata.json')
    return frame


def main(root=ROOT,argv=None):
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args(argv); root=Path(root)
    if any((root/'artifacts/alzheimers/final_model').rglob('selection_manifest.json')) or any((root/'research/results/alzheimers/hybrid').rglob('experiment_metadata.json')):
        raise RuntimeError('Downstream model exists; preserve prior results')
    out=root/'research/results/alzheimers/qnn'
    for c in CONFIGS:
        if (out/c/'experiment_metadata.json').exists() and not args.overwrite:
            raise RuntimeError('Completed QNN exists; use --overwrite only before downstream work')
    loaded=load_comparison(root)
    print('Matched QSVM and VQC artefacts verified. Test files not opened.',flush=True)
    torch.set_num_threads(CPU_THREADS); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    frame=pd.concat([run_configuration(root,c,loaded[c]) for c in CONFIGS],ignore_index=True)
    frame.to_csv(out/'all_qnn_results.csv',index=False)
    pivot=frame.pivot(index='configuration',columns='model',values='roc_auc')
    for name in ['matched_classical_svm','qsvm','vqc']: pivot['qnn_minus_'+name]=pivot[MODEL]-pivot[name]
    pivot.to_csv(out/'roc_auc_differences.csv')
    fig,ax=plt.subplots(figsize=(10,5)); pivot[['matched_classical_svm','qsvm','vqc',MODEL]].plot.bar(ax=ax,rot=0); ax.set(ylim=(0,1.05),ylabel='Validation ROC-AUC',title='Matched four-feature experiments'); save_plot(fig,out/'roc_auc_comparison.png')
    print(frame[['configuration','model','accuracy','f1_score','roc_auc']].to_string(index=False))
    print('Phase 3 Step 3 complete. Test files were not opened.')

if __name__=='__main__': main()
