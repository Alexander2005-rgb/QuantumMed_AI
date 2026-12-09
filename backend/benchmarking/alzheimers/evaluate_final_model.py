"""Phase 5.2b: one-time paired test evaluation of the two frozen neural models."""
import sys,time,os,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve,ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve
ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.benchmarking.alzheimers.select_final_model import (FINAL,EVAL,BOOTSTRAPS,BOOTSTRAP_SEED,now,info,checked,load_frozen_model)
from backend.benchmarking.alzheimers.run_repeated_experiments import (RESULTS,CONFIGS,EPOCHS,CPU_THREADS,THRESHOLD,BATCH_SIZE,load_inputs,experiment_config,read_json,save_json,sha256,calculate_metrics)
from backend.ml.alzheimers.train_dnn import epoch_pass
METRICS=['accuracy','balanced_accuracy','precision','sensitivity','specificity','f1_score','roc_auc','average_precision','mcc','brier_score']

def bootstrap_indices(y,n=BOOTSTRAPS):
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    groups=[np.flatnonzero(y==i) for i in [0,1]]
    if not all(len(g) for g in groups): raise ValueError('Both classes required')
    return np.array([np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]) for _ in range(n)])

def bootstrap(y,p,indices):
    rows=[]
    for i,idx in enumerate(indices):
        m=calculate_metrics(y[idx],p[idx]); rows.append(dict(iteration=i+1,**{k:m[k] for k in METRICS}))
    frame=pd.DataFrame(rows); point=calculate_metrics(y,p); ci=[]
    for k in METRICS:
        v=frame[k]; lo,hi=np.quantile(v,[.025,.975])
        ci.append(dict(metric=k,test_value=point[k],bootstrap_mean=v.mean(),bootstrap_std=v.std(ddof=1),ci95_lower=lo,ci95_upper=hi,resamples=len(frame)))
    return frame,pd.DataFrame(ci)

def save(fig,out,name):
    fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight'); fig.savefig(out/f'{name}.svg',bbox_inches='tight'); plt.close(fig)

def plots(y,p,m,ci,boot,out):
    out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(); ConfusionMatrixDisplay.from_predictions(y,p>=THRESHOLD,labels=[0,1],ax=ax,colorbar=False); ax.set_title('Frozen model: test confusion matrix'); save(fig,out,'confusion_matrix')
    fpr,tpr,_=roc_curve(y,p); fig,ax=plt.subplots(); ax.plot(fpr,tpr,label=f'AUC={m["roc_auc"]:.4f}'); ax.plot([0,1],[0,1],'--'); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Test ROC curve'); ax.legend(); save(fig,out,'roc_curve')
    pr,re,_=precision_recall_curve(y,p); fig,ax=plt.subplots(); ax.plot(re,pr,label=f'AP={m["average_precision"]:.4f}'); ax.axhline(y.mean(),linestyle='--'); ax.set(xlabel='Recall',ylabel='Precision',title='Test precision–recall curve'); ax.legend(); save(fig,out,'precision_recall_curve')
    actual,pred=calibration_curve(y,p,n_bins=10,strategy='uniform'); fig,ax=plt.subplots(); ax.plot(pred,actual,'o-',label=f'Brier={m["brier_score"]:.4f}'); ax.plot([0,1],[0,1],'--'); ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed positive fraction',title='Test calibration (nonempty bins)'); ax.legend(); save(fig,out,'calibration_curve')
    pd.DataFrame(dict(mean_probability=pred,observed_fraction=actual)).to_csv(out.parent/'calibration_points.csv',index=False)
    fig,ax=plt.subplots(); ax.hist(boot.roc_auc,bins=25); ax.axvline(m['roc_auc'],linestyle='--'); ax.set(xlabel='ROC-AUC',ylabel='Bootstrap frequency',title='Stratified bootstrap ROC-AUC'); save(fig,out,'bootstrap_roc_auc')
    fig,ax=plt.subplots(figsize=(8,6)); yy=np.arange(len(ci)); ax.hlines(yy,ci.ci95_lower,ci.ci95_upper); ax.scatter(ci.test_value,yy); ax.set(yticks=yy,yticklabels=ci.metric,xlabel='Metric value',title='Test estimates and 95% percentile intervals'); ax.invert_yaxis(); save(fig,out,'confidence_intervals')
    subset=['accuracy','balanced_accuracy','sensitivity','f1_score','roc_auc']; x=np.arange(len(subset)); fig,ax=plt.subplots(figsize=(8,4)); ax.bar(x-.18,[m['selected_validation_metrics'][k] for k in subset],.36,label='Validation'); ax.bar(x+.18,[m[k] for k in subset],.36,label='Test'); ax.set(xticks=x,xticklabels=subset,ylim=(0,1)); ax.tick_params(axis='x',rotation=20); ax.legend(); save(fig,out,'validation_vs_test')

def main(root=ROOT):
    root=Path(root); out=root/EVAL; final=root/FINAL; out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise RuntimeError('Evaluation directory not empty; do not repeat test evaluation')
    torch.set_num_threads(CPU_THREADS); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    bundlepath=final/'selection_bundle.json'; bundle=read_json(bundlepath)
    if bundle['status']!='frozen' or set(bundle['configurations'])!=set(CONFIGS) or bundle['test_set_used_at_selection'] is not False: raise RuntimeError('Both models must be frozen first')
    meta,data=load_inputs(root); cfgpath=root/RESULTS/'experiment_config.json'; cfg=read_json(cfgpath)
    if cfg!=experiment_config(root,meta,EPOCHS,'full'): raise RuntimeError('Benchmark provenance mismatch')
    split=read_json(root/'datasets/metadata/alzheimers_split_indices.json'); ids=np.array(split['test_indices'])
    models={}; manifests={}
    for name in CONFIGS:
        path=checked(root,bundle['configurations'][name]); m=read_json(path); pc=meta['configurations'][name]
        if (m['configuration']!=name or m['selection_status']!='frozen' or m['test_set_used_at_selection'] is not False or m['classification_threshold']!=THRESHOLD or m['experiment_config_sha256']!=sha256(cfgpath) or m['preprocessing_metadata_sha256']!=cfg['preprocessing_metadata_sha256'] or m['source_hashes']!=cfg['source_hashes'] or m['versions']!=cfg['versions'] or m['preprocessor']!=pc['artefacts']['preprocessor'] or m['test_dataset']!=pc['datasets']['test']['classical'] or m['feature_columns']!=pc['classical_feature_order'] or m['split_sha256']!=meta['split_sha256'] or m['bootstrap_resamples']!=BOOTSTRAPS or m['bootstrap_seed']!=BOOTSTRAP_SEED or m['bootstrap_confidence_level']!=.95): raise RuntimeError('Frozen manifest mismatch')
        checked(root,m['preprocessor']); models[name]=load_frozen_model(root,m,path.parent/'selected_model.pth'); manifests[name]=m
    # Exclusive, permanent start marker BEFORE reading test feature or label files.
    with (out/'evaluation_started.json').open('x',encoding='utf-8') as f:
        json.dump(dict(status='started',started_at=now(),bundle_sha256=sha256(bundlepath)),f); f.flush(); os.fsync(f.fileno())
    scores={}; labels=None; metrics={}; bootframes={}; report=['# QuantumMed AI — Alzheimer’s final evaluation','Synthetic dataset; research only. Neural model families selected using validation only. Classical baselines are reported on validation only. No clinical diagnosis or quantum advantage established.']
    for name,m in manifests.items():
        directory=out/name; directory.mkdir(); path=checked(root,m['test_dataset']); df=pd.read_csv(path)
        if df.columns.tolist()!=m['feature_columns']+['Diagnosis'] or len(df)!=len(ids): raise RuntimeError('Test schema mismatch')
        X=df[m['feature_columns']].to_numpy(np.float32); y=df.Diagnosis.to_numpy()
        if not np.isfinite(X).all() or set(np.unique(y))!={0,1}: raise RuntimeError('Invalid test input')
        y=y.astype(int)
        if labels is None: labels=y; indices=bootstrap_indices(y)
        else: np.testing.assert_array_equal(labels,y)
        loader=DataLoader(TensorDataset(torch.from_numpy(X),torch.from_numpy(y.astype(np.float32))),batch_size=BATCH_SIZE,shuffle=False)
        t=time.perf_counter(); loss,p,actual=epoch_pass(models[name],loader,nn.BCEWithLogitsLoss(),torch.device('cpu')); elapsed=time.perf_counter()-t
        np.testing.assert_array_equal(actual,y); p=p.astype(float)
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise RuntimeError('Invalid probabilities')
        row=calculate_metrics(y,p); row.update(configuration=name,model=m['model'],seed=m['seed'],threshold=THRESHOLD,test_samples=len(y),positive_samples=int(y.sum()),negative_samples=int(len(y)-y.sum()),test_loss=loss,test_evaluation_seconds=elapsed,parameter_count=m['parameter_count'],quantum_parameters=m['quantum_parameters'],checkpoint_sha256=m['checkpoint_sha256'],test_sha256=m['test_dataset']['sha256'],test_set_used=True,research_only=True)
        save_json(row,directory/'test_metrics.json'); pd.DataFrame(dict(sample_index=np.arange(len(y)),source_row_index=ids,actual=y,predicted=(p>=THRESHOLD).astype(int),positive_probability=p)).to_csv(directory/'test_predictions.csv',index=False)
        boot,ci=bootstrap(y,p,indices); boot.to_csv(directory/'bootstrap_results.csv',index=False); ci.to_csv(directory/'confidence_intervals.csv',index=False)
        pd.DataFrame([dict(metric=k,validation=m['selected_validation_metrics'][k],test=row[k]) for k in METRICS]).to_csv(directory/'validation_vs_test.csv',index=False)
        plots(y,p,{**row,'selected_validation_metrics':m['selected_validation_metrics']},ci,boot,directory/'figures')
        metrics[name]=row; bootframes[name]=boot; scores[name]=p
        base=m['best_classical_baseline_validation']; report.extend([f'## {name}',f'Frozen {m["model"]}, seed {m["seed"]}, threshold {THRESHOLD}. Best classical validation baseline: {base["model"]}, AUC {base["roc_auc"]:.4f}.','| Metric | Validation | Test | 95% bootstrap interval |','|---|---:|---:|---:|']+[f'| {r.metric} | {m["selected_validation_metrics"][r.metric]:.4f} | {r.test_value:.4f} | {r.ci95_lower:.4f} to {r.ci95_upper:.4f} |' for r in ci.itertuples()]+[f'![Calibration]({name}/figures/calibration_curve.png)',f'![ROC]({name}/figures/roc_curve.png)'])
        print(f'{name}: test AUC {row["roc_auc"]:.4f}',flush=True)
    pd.DataFrame(metrics.values()).to_csv(out/'final_model_comparison.csv',index=False)
    dif=[]
    for k in METRICS:
        d=bootframes['full_assessment'][k]-bootframes['reduced_screening'][k]; lo,hi=np.quantile(d,[.025,.975]); dif.append(dict(metric=k,full_minus_reduced=metrics['full_assessment'][k]-metrics['reduced_screening'][k],ci95_lower=lo,ci95_upper=hi,resamples=BOOTSTRAPS))
    pd.DataFrame(dif).to_csv(out/'paired_configuration_differences.csv',index=False)
    report.extend(['## Limitations','Percentile intervals from 2,000 paired, class-stratified resamples are conditional on frozen models, observed class counts and this synthetic cohort. No retraining, external validation, calibration fitting or threshold tuning. The full model may rely on diagnosis-related variables. Paired differences are descriptive, not causal. No future-onset prediction.','## Reproducibility',f'Bundle SHA-256: {sha256(bundlepath)}. Bootstrap seed: {BOOTSTRAP_SEED}.'])
    (out/'final_research_report.md').write_text('\n\n'.join(report[:2])+'\n\n'+'\n'.join(report[2:]),encoding='utf-8')
    files=[info(root,p) for p in sorted(out.rglob('*')) if p.is_file()]
    save_json(dict(status='completed',completed_at=now(),bundle_sha256=sha256(bundlepath),bootstrap_resamples=BOOTSTRAPS,files=files),out/'evaluation_completed.json')
    print('Both frozen models evaluated; final report saved.')

if __name__=='__main__': main()
