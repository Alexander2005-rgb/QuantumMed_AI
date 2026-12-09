"""Phase 5.1: verify all 20 runs and analyse paired validation results."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t, ttest_rel

ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.benchmarking.alzheimers.run_repeated_experiments import (
    ROOT, RESULTS, ARTIFACTS, SEEDS, MODELS, CONFIGS, EPOCHS, load_inputs,
    experiment_config, read_json, verify_run, sha256, atomic_csv)

METRICS=['accuracy','balanced_accuracy','precision','sensitivity','specificity','f1_score',
         'roc_auc','average_precision','mcc','brier_score','training_time_seconds',
         'inference_ms_per_sample','parameter_count']


def stats(x):
    x=np.asarray(x,dtype=float)
    if len(x)<2 or not np.isfinite(x).all(): raise ValueError('Invalid statistics input')
    n=len(x); mean=float(x.mean()); sd=float(x.std(ddof=1)); half=float(t.ppf(.975,n-1)*sd/np.sqrt(n))
    return dict(runs=n,mean=mean,std=sd,minimum=float(x.min()),maximum=float(x.max()),ci95_lower=mean-half,ci95_upper=mean+half)


def analyse(frame):
    summary=[]; paired=[]; differences=[]
    for name in CONFIGS:
        cfg=frame[frame.configuration==name]
        for model in MODELS:
            rows=cfg[cfg.model==model].set_index('seed').loc[SEEDS]
            for metric in METRICS:
                summary.append(dict(configuration=name,model=model,metric=metric,**stats(rows[metric])))
        for metric in METRICS:
            piv=cfg.pivot(index='seed',columns='model',values=metric).loc[SEEDS]
            a=piv['classical_dnn'].to_numpy(); b=piv['hybrid'].to_numpy(); d=b-a
            s=stats(d)
            # Constant paired differences have no estimable t-test standard error.
            valid=not np.isclose(s['std'],0,atol=1e-15,rtol=0)
            test=ttest_rel(b,a) if metric=='roc_auc' and valid else None
            paired.append(dict(configuration=name,metric=metric,paired_runs=len(d),dnn_mean=float(a.mean()),hybrid_mean=float(b.mean()),
                mean_difference_hybrid_minus_dnn=s['mean'],difference_std=s['std'],ci95_lower=s['ci95_lower'],ci95_upper=s['ci95_upper'],
                t_statistic_exploratory=float(test.statistic) if test is not None else np.nan,
                p_value_exploratory=float(test.pvalue) if test is not None else np.nan,
                inference_status='degenerate variance; no t-test' if not valid else 'exploratory' if metric=='roc_auc' else 'descriptive',
                interpretation='hybrid higher' if s['mean']>0 else 'hybrid lower' if s['mean']<0 else 'equal observed means'))
            for seed,aa,bb,dd in zip(SEEDS,a,b,d):
                differences.append(dict(configuration=name,metric=metric,seed=seed,classical_dnn=aa,hybrid=bb,hybrid_minus_dnn=dd))
    paired=pd.DataFrame(paired)
    paired['holm_adjusted_p_value']=np.nan
    # Two predeclared primary comparisons. Missing p-values are not treated as significant.
    primary=paired.loc[(paired.metric=='roc_auc') & paired.p_value_exploratory.notna(),'p_value_exploratory'].sort_values()
    running=0.
    for rank,(idx,p) in enumerate(primary.items()):
        running=max(running,min(1.,(len(CONFIGS)-rank)*p)); paired.loc[idx,'holm_adjusted_p_value']=running
    return pd.DataFrame(summary),paired,pd.DataFrame(differences)


def save(fig,directory,name):
    fig.tight_layout()
    fig.savefig(directory/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(directory/f'{name}.svg',bbox_inches='tight')
    plt.close(fig)


def plots(frame,summary,paired,differences,directory):
    directory.mkdir(parents=True,exist_ok=True)
    for metric in ['roc_auc','balanced_accuracy','f1_score','sensitivity','specificity','brier_score','training_time_seconds','inference_ms_per_sample']:
        fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
        for ax,name in zip(axes,CONFIGS):
            s=summary[(summary.configuration==name)&(summary.metric==metric)].set_index('model').loc[MODELS]
            means=s['mean'].to_numpy(); bounds=np.vstack([means-s.ci95_lower.to_numpy(),s.ci95_upper.to_numpy()-means])
            ax.errorbar([0,1],means,yerr=bounds,fmt='o',capsize=5,label='Mean and 95% t interval')
            for i,model in enumerate(MODELS):
                rows=frame[(frame.configuration==name)&(frame.model==model)].set_index('seed').loc[SEEDS]
                ax.scatter(i+np.linspace(-.12,.12,len(SEEDS)),rows[metric],alpha=.65,s=20)
            ax.set(xticks=[0,1],xticklabels=['DNN','Hybrid'],title=name.replace('_',' ').title(),ylabel=metric.replace('_',' '))
            ax.grid(axis='y',alpha=.2)
        fig.suptitle('Validation: five training seeds per model (95% t intervals)')
        save(fig,directory,f'{metric}_confidence_intervals')
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,name in zip(axes,CONFIGS):
        subset=differences[(differences.configuration==name)&(differences.metric=='roc_auc')]
        for row in subset.itertuples():
            ax.plot([0,1],[row.classical_dnn,row.hybrid],marker='o',label=str(row.seed),alpha=.8)
        ax.set(xticks=[0,1],xticklabels=['DNN','Hybrid'],ylabel='Validation ROC-AUC',title=name.replace('_',' ').title()); ax.grid(alpha=.2)
    axes[-1].legend(title='Seed',fontsize=8); save(fig,directory,'paired_roc_auc')
    fig,ax=plt.subplots(figsize=(7,3.5)); p=paired[paired.metric=='roc_auc'].set_index('configuration').loc[list(CONFIGS)]
    mean=p.mean_difference_hybrid_minus_dnn.to_numpy()
    ax.errorbar(mean,[0,1],xerr=np.vstack([mean-p.ci95_lower.to_numpy(),p.ci95_upper.to_numpy()-mean]),fmt='o',capsize=5)
    ax.axvline(0,linestyle='--',color='grey'); ax.set(yticks=[0,1],yticklabels=['Full assessment','Reduced screening'],xlabel='Hybrid − DNN validation ROC-AUC',title='Paired mean differences (95% t intervals)')
    save(fig,directory,'paired_roc_auc_differences')
    fig,ax=plt.subplots(figsize=(8,4))
    for (name,model),rows in frame.groupby(['configuration','model']):
        rows=rows.sort_values('seed'); ax.plot(rows.seed,rows.roc_auc,marker='o',label=f'{name} / {model}')
    ax.set(xticks=SEEDS,xlabel='Training seed',ylabel='Validation ROC-AUC',title='Seed-to-seed model stability'); ax.legend(fontsize=8); save(fig,directory,'seed_stability')


def main(root=ROOT,argv=None):
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args(argv)
    root=Path(root); mode='smoke' if args.smoke else 'full'; epochs=2 if args.smoke else EPOCHS
    results=RESULTS.with_name('benchmarking_smoke') if args.smoke else RESULTS
    artifacts=ARTIFACTS.with_name('benchmarking_smoke') if args.smoke else ARTIFACTS
    out=root/results
    if (out/'training.lock').exists(): raise RuntimeError('Training lock exists; finish training first')
    meta,data=load_inputs(root); path=out/'experiment_config.json'; config=read_json(path)
    if config!=experiment_config(root,meta,epochs,mode): raise RuntimeError('Experiment provenance mismatch')
    config_hash=sha256(path); rows=[]
    for name,(features,partitions) in data.items():
        for seed in SEEDS:
            pair=[verify_run(root,results,artifacts,name,model,seed,config_hash,partitions,features,epochs) for model in MODELS]
            if pair[0]['shared_initialisation_sha256']!=pair[1]['shared_initialisation_sha256']: raise RuntimeError('Unmatched initialisation')
            rows.extend(pair)
    frame=pd.DataFrame(rows)
    if len(frame)!=20 or frame.duplicated(['configuration','model','seed']).any(): raise RuntimeError('Incomplete or duplicate experiments')
    atomic_csv(frame,out/'repeated_runs.csv')
    summary,paired,differences=analyse(frame)
    atomic_csv(summary,out/'summary_statistics.csv'); atomic_csv(paired,out/'paired_statistics.csv'); atomic_csv(differences,out/'seed_differences.csv')
    publication=summary.copy()
    publication['mean_sd']=publication.apply(lambda r:f'{r["mean"]:.4f} ± {r["std"]:.4f}',axis=1)
    atomic_csv(publication.pivot(index=['configuration','metric'],columns='model',values='mean_sd').reset_index(),out/'publication_table.csv')
    plots(frame,summary,paired,differences,out/'figures')
    primary=paired[paired.metric=='roc_auc']
    report=['# Alzheimer’s repeated benchmarking',f'Mode: {mode}. Validation only; synthetic data; no test evaluation.',
        'Five matched seeds per feature configuration. Intervals are unbounded Student t intervals across seeds on fixed data; not patient-population confidence intervals.',
        'Two-sided paired t-tests for ROC-AUC are exploratory; Holm adjustment across the two configurations. Constant paired differences have no estimable t-test. Other metrics are descriptive.',
        'Training time includes epoch validation and best-checkpoint writes, excludes model creation and final reporting. Inference is median of five warm batch passes on encoded validation data; excludes preprocessing.',
        'No clinical validity or physical quantum advantage can be inferred.','',primary.to_string(index=False)]
    (out/'benchmark_report.md').write_text('\n\n'.join(report),encoding='utf-8')
    print(primary.to_string(index=False)); print(f'20 verified runs analysed ({mode}); test files not opened.')

if __name__=='__main__': main()
