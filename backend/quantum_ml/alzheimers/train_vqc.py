"""Phase 3.2: VQC on the exact Phase 3.1 subsets, validation only."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, precision_recall_curve

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from backend.ml.alzheimers.train_classical import calculate_metrics, sha256, save_json, save_plot, TARGET, SEED, THRESHOLD
if __package__:
    from .train_qsvm import load_data, CONFIGS, SIZES
    from .vqc_model import AlzheimersVQC, FEATURES, validate_angles, versions
else:
    from train_qsvm import load_data, CONFIGS, SIZES
    from vqc_model import AlzheimersVQC, FEATURES, validate_angles, versions


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_matched(root):
    meta,data,meta_hash=load_data(root) # training/validation only
    base=root/'research/results/alzheimers/qsvm'
    manifest_path=base/'matched_subset_indices.json'
    manifest=read_json(manifest_path)
    if (manifest['seed']!=SEED or manifest['preprocessing_metadata_sha256']!=meta_hash
        or manifest['test_set_used'] is not False):
        raise RuntimeError('Matched subset manifest mismatch')
    result={}
    for config in CONFIGS:
        out=base/config
        old=read_json(out/'experiment_metadata.json')
        if (old['configuration']!=config or old['preprocessing_metadata_sha256']!=meta_hash
            or old['test_set_used'] is not False or old['feature_columns']!=FEATURES
            or old['threshold']!=THRESHOLD or old['seed']!=SEED):
            raise RuntimeError('QSVM experiment metadata mismatch')
        subsets={}
        provenance={'preprocessing_metadata_sha256':meta_hash,
                    'matched_subset_indices_sha256':sha256(manifest_path),
                    'qsvm_experiment_metadata_sha256':sha256(out/'experiment_metadata.json')}
        for part,size in SIZES.items():
            path=out/f'quantum_{part}_subset.csv'
            digest=sha256(path)
            if digest!=old[f'{part}_subset_sha256']:
                raise RuntimeError(f'Subset hash mismatch: {path}')
            df=pd.read_csv(path)
            pos=np.asarray(manifest['partition_row_indices'][part])
            ids=np.asarray(manifest['source_row_indices'][part])
            X,y,source=data[config][part]
            if (pos.shape!=(size,) or pos.dtype.kind not in 'iu' or len(np.unique(pos))!=size
                or np.any(pos<0) or np.any(pos>=len(X)) or ids.shape!=(size,)
                or df.columns.tolist()!=['partition_row_index','source_row_index']+FEATURES+[TARGET]
                or len(df)!=size or not np.array_equal(df['partition_row_index'],pos)
                or not np.array_equal(df['source_row_index'],ids)
                or not np.array_equal(source[pos],ids) or not np.array_equal(y[pos],df[TARGET])
                or set(df[TARGET].unique())!={0,1}):
                raise ValueError(f'Subset alignment failed: {config}/{part}')
            angles=validate_angles(df[FEATURES])
            np.testing.assert_allclose(angles,X[pos],atol=1e-12,rtol=1e-12)
            subsets[part]=(angles,y[pos],ids,pos)
            provenance[f'{part}_subset_sha256']=digest
        _,actual,ids,pos=subsets['validation']
        rows=[]; scores={}
        for model,artefact in [('qsvm','alzheimers_qsvm'),('matched_classical_svm','matched_classical_svm')]:
            metric_path=out/'metrics'/f'{model}_metrics.json'
            row=read_json(metric_path)
            path=out/'predictions'/f'{model}_predictions.csv'
            art=old['models'][artefact]
            if (row['configuration']!=config or row['model']!=model or row['test_set_used'] is not False
                or row['threshold']!=THRESHOLD or row['train_samples']!=SIZES['train']
                or row['validation_samples']!=SIZES['validation'] or row['feature_count']!=4
                or sha256(path)!=row['predictions_sha256'] or row['model_sha256']!=art['sha256']
                or sha256(root/art['path'])!=art['sha256']):
                raise RuntimeError(f'Baseline integrity failed: {config}/{model}')
            pred=pd.read_csv(path)
            p=pred['positive_probability'].to_numpy(dtype=float)
            if (not np.array_equal(pred['actual'],actual) or not np.array_equal(pred['source_row_index'],ids)
                or not np.array_equal(pred['partition_row_index'],pos) or not np.isfinite(p).all()
                or np.any(p<0) or np.any(p>1) or not np.array_equal(pred['predicted'],(p>=THRESHOLD).astype(int))):
                raise RuntimeError('Baseline prediction alignment failed')
            for k,v in calculate_metrics(actual,p).items():
                if not np.isclose(row[k],v,atol=1e-8,rtol=0):
                    raise RuntimeError(f'Baseline metric mismatch: {model}/{k}')
            provenance[f'{model}_metrics_sha256']=sha256(metric_path)
            provenance[f'{model}_predictions_sha256']=sha256(path)
            rows.append(row); scores[model]=p
        result[config]=(subsets,provenance,rows,scores)
    return result


def run_configuration(root,config,loaded,maxiter=100,shots=1024):
    subsets,provenance,rows,scores=loaded
    rows=list(rows); scores=dict(scores)
    X,y,_,_=subsets['train']
    V,actual,ids,pos=subsets['validation']
    out=root/'research/results/alzheimers/vqc'/config
    art=root/'artifacts/alzheimers/quantum_models'/config
    for p in [out,out/'figures',art]: p.mkdir(parents=True,exist_ok=True)
    print(f'\n{config}: fitting VQC',flush=True)
    model=AlzheimersVQC(maxiter=maxiter,shots=shots,seed=SEED)
    start=time.perf_counter(); model.fit(X,y); training=time.perf_counter()-start
    p=model.predict_proba(V)[:,1]
    times=[]
    for _ in range(3):
        start=time.perf_counter(); model.predict_proba(V); times.append(time.perf_counter()-start)
    inference=float(np.median(times))
    path=art/'alzheimers_vqc.joblib'
    model.save(path,config,provenance)
    np.testing.assert_allclose(AlzheimersVQC.load(path).predict_proba(V)[:,1],p,atol=1e-8,rtol=0)
    predicted=(p>=THRESHOLD).astype(int)
    pred_path=out/'validation_predictions.csv'
    pd.DataFrame({'partition_row_index':pos,'source_row_index':ids,'actual':actual,
                  'predicted':predicted,'positive_probability':p}).to_csv(pred_path,index=False)
    history=pd.DataFrame(model.history,columns=['evaluation','loss'])
    if history.empty: raise RuntimeError('No VQC objective history returned')
    history.to_csv(out/'training_history.csv',index=False)
    row=calculate_metrics(actual,p)
    row.update(configuration=config,model='vqc',seed=SEED,threshold=THRESHOLD,feature_count=4,
        num_qubits=4,trainable_parameters=12,shots=shots,objective_evaluations=len(history),
        train_samples=len(X),validation_samples=len(V),training_time_seconds=training,
        inference_time_seconds=inference,inference_ms_per_sample=1000*inference/len(V),
        model_sha256=sha256(path),predictions_sha256=sha256(pred_path),test_set_used=False,research_only=True)
    save_json(row,out/'validation_metrics.json')
    (out/'feature_map.txt').write_text(str(model.feature_map.decompose().draw(output='text')),encoding='utf-8')
    (out/'ansatz.txt').write_text(str(model.ansatz.decompose().draw(output='text')),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(history.evaluation,history.loss)
    ax.set(xlabel='Objective evaluation (not epoch)',ylabel='Cross-entropy',title=f'{config}: COBYLA objective')
    save_plot(fig,out/'figures/training_loss.png')
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(actual,predicted,labels=[0,1],ax=ax,colorbar=False)
    ax.set_title(f'{config}: VQC validation'); save_plot(fig,out/'figures/confusion_matrix.png')
    rows.append(row); scores['vqc']=p
    frame=pd.DataFrame(rows).sort_values('roc_auc',ascending=False)
    frame.to_csv(out/'model_comparison.csv',index=False)
    for curve in ['roc','precision_recall']:
        fig,ax=plt.subplots(figsize=(7,5))
        for name,prob in scores.items():
            m=calculate_metrics(actual,prob)
            if curve=='roc': x,z,_=roc_curve(actual,prob); label=f"{name} (AUC={m['roc_auc']:.3f})"
            else: z,x,_=precision_recall_curve(actual,prob); label=f"{name} (AP={m['average_precision']:.3f})"
            ax.plot(x,z,label=label)
        if curve=='roc':
            ax.plot([0,1],[0,1],'--',label='Chance'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else:
            ax.axhline(actual.mean(),linestyle='--',label='Positive prevalence'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.set_title(f'{config}: matched validation'); ax.legend(fontsize=8)
        save_plot(fig,out/'figures'/f'{curve}_comparison.png')
    fig,ax=plt.subplots(figsize=(9,5))
    frame.set_index('model')[['accuracy','balanced_accuracy','f1_score','roc_auc']].T.plot.bar(ax=ax,rot=15)
    ax.set(ylim=(0,1.05),ylabel='Validation score',title=config); save_plot(fig,out/'figures/metric_comparison.png')
    save_json({'configuration':config,**provenance,'feature_columns':FEATURES,
        'num_qubits':4,'feature_reps':2,'ansatz_reps':2,'entanglement':'linear','trainable_parameters':12,
        'optimizer':'COBYLA','maxiter':maxiter,'shots':shots,'seed':SEED,'inference_seed':SEED+1,
        'loss':'cross_entropy','interpret':'hamming_parity','threshold':THRESHOLD,'optimizer_result':model.optimizer_result,
        'train_samples':len(X),'validation_samples':len(V),'matched_qsvm_subsets':True,
        'model_sha256':sha256(path),'predictions_sha256':sha256(pred_path),'history_sha256':sha256(out/'training_history.csv'),
        'metrics_sha256':sha256(out/'validation_metrics.json'),'versions':versions(),
        'source_hashes':{n:sha256(Path(__file__).with_name(n+'.py')) for n in ['vqc_model','train_vqc','qsvm_model','train_qsvm']},
        'timing_note':'Median of three full validation calls including fresh sampler/QNN construction; batch throughput not single-record latency.',
        'test_set_used':False,'research_only':True},out/'experiment_metadata.json')
    return frame


def main(root=ROOT,argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite',action='store_true',help='Intentional rerun before QNN or final selection')
    args=parser.parse_args(argv); root=Path(root)
    if any((root/'artifacts/alzheimers/final_model').rglob('selection_manifest.json')) or any((root/'research/results/alzheimers/qnn').rglob('experiment_metadata.json')):
        raise RuntimeError('Downstream experiment or frozen model exists')
    out=root/'research/results/alzheimers/vqc'
    for c in CONFIGS:
        if (out/c/'experiment_metadata.json').exists() and not args.overwrite:
            raise RuntimeError('Completed VQC exists; --overwrite only before downstream experiments')
    loaded=load_matched(root)
    print('All matched subsets and QSVM baselines verified; test files not opened.',flush=True)
    frame=pd.concat([run_configuration(root,c,loaded[c]) for c in CONFIGS],ignore_index=True)
    frame.to_csv(out/'all_vqc_results.csv',index=False)
    pivot=frame.pivot(index='configuration',columns='model',values='roc_auc')
    pivot['vqc_minus_qsvm']=pivot['vqc']-pivot['qsvm']
    pivot['vqc_minus_matched_classical_svm']=pivot['vqc']-pivot['matched_classical_svm']
    pivot.to_csv(out/'roc_auc_differences.csv')
    fig,ax=plt.subplots(figsize=(9,5)); pivot[['matched_classical_svm','qsvm','vqc']].plot.bar(ax=ax,rot=0)
    ax.set(ylim=(0,1.05),ylabel='Validation ROC-AUC',title='Matched four-feature experiments'); save_plot(fig,out/'roc_auc_comparison.png')
    print(frame[['configuration','model','accuracy','f1_score','roc_auc']].to_string(index=False))
    print('Phase 3 Step 2 complete. Test files were not opened.')

if __name__=='__main__': main()
