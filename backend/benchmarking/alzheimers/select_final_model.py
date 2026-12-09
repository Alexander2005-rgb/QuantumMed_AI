"""Phase 5.2a: freeze both neural models using verified validation runs only."""
import sys, shutil, tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.benchmarking.alzheimers.run_repeated_experiments import (
    RESULTS, ARTIFACTS, CONFIGS, SEEDS, MODELS, EPOCHS, CPU_THREADS, THRESHOLD,
    load_inputs, experiment_config, verify_run, run_paths, read_json, save_json, sha256, create_model)
from backend.ml.alzheimers.train_dnn import check_baselines, predict_batches
from backend.ml.alzheimers.classical_dnn import parameter_count
import pandas as pd
FINAL=Path('artifacts/alzheimers/final_model')
EVAL=Path('research/results/alzheimers/final_evaluation')
BOOTSTRAPS=2000
BOOTSTRAP_SEED=2026

def now(): return datetime.now(timezone.utc).isoformat()
def info(root,path): return {'path':path.relative_to(root).as_posix(),'sha256':sha256(path)}
def checked(root,item):
    p=root/item['path']
    if sha256(p)!=item['sha256']: raise RuntimeError(f'Integrity mismatch: {p}')
    return p

def choose(rows):
    stats=[]
    for model in MODELS:
        runs=[r for r in rows if r['model']==model]
        if sorted(r['seed'] for r in runs)!=SEEDS: raise RuntimeError('Missing seeds')
        s={'model':model,'runs':len(runs)}
        for metric in ['roc_auc','sensitivity','f1_score','accuracy','balanced_accuracy','brier_score','training_time_seconds']:
            vals=np.array([r[metric] for r in runs],dtype=float)
            if not np.isfinite(vals).all(): raise RuntimeError('Nonfinite validation metrics')
            s['mean_'+metric]=float(vals.mean())
            s['std_'+metric]=float(vals.std(ddof=1))
        stats.append(s)
    stats.sort(key=lambda r:(-r['mean_roc_auc'],-r['mean_sensitivity'],-r['mean_f1_score'],r['model']!='classical_dnn'))
    winner=stats[0]
    row=min((r for r in rows if r['model']==winner['model']),key=lambda r:(abs(r['roc_auc']-winner['mean_roc_auc']),r['seed']))
    return row,stats

def load_frozen_model(root,manifest,checkpoint_path):
    if sha256(checkpoint_path)!=manifest['checkpoint_sha256']: raise RuntimeError('Checkpoint hash mismatch')
    c=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    expected={k:manifest[k] for k in ['configuration','seed','input_features','feature_columns','best_epoch','parameter_count','quantum_parameters','classification_threshold','experiment_config_sha256','train_sha256','validation_sha256','preprocessor_sha256','shared_initialisation_sha256']}
    expected['model_name']=manifest['model']
    expected['num_qubits']=4 if manifest['model']=='hybrid' else 0
    expected['num_layers']=2 if manifest['model']=='hybrid' else 0
    for k,v in expected.items():
        if c[k]!=v: raise RuntimeError(f'Checkpoint metadata mismatch: {k}')
    model=create_model(manifest['model'],manifest['input_features'],manifest['seed'])
    model.load_state_dict(c['model_state_dict'],strict=True); model.eval()
    if parameter_count(model)!=manifest['parameter_count']: raise RuntimeError('Parameter mismatch')
    return model

def main(root=ROOT):
    root=Path(root); final=root/FINAL; final.mkdir(parents=True,exist_ok=True)
    if any(final.iterdir()) or (root/EVAL/'evaluation_started.json').exists():
        raise RuntimeError('Final directory is not empty or evaluation started; do not overwrite frozen models')
    if (root/RESULTS/'training.lock').exists(): raise RuntimeError('Benchmark still locked')
    torch.set_num_threads(CPU_THREADS); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    meta,data=load_inputs(root); cfgpath=root/RESULTS/'experiment_config.json'; cfg=read_json(cfgpath)
    if cfg!=experiment_config(root,meta,EPOCHS,'full'): raise RuntimeError('Full benchmark provenance mismatch')
    config_hash=sha256(cfgpath); chosen={}
    for name,(features,partitions) in data.items():
        rows=[]
        for seed in SEEDS:
            pair=[verify_run(root,RESULTS,ARTIFACTS,name,m,seed,config_hash,partitions,features,EPOCHS) for m in MODELS]
            if pair[0]['shared_initialisation_sha256']!=pair[1]['shared_initialisation_sha256']: raise RuntimeError('Unmatched initialisation')
            rows.extend(pair)
        row,stats=choose(rows)
        baselines,_=check_baselines(root,name,features,partitions,meta)
        baseline=sorted(baselines,key=lambda r:(-r['roc_auc'],-r['sensitivity'],-r['f1_score'],r['model']))[0]
        run,checkpoint=run_paths(root,RESULTS,ARTIFACTS,name,row['model'],row['seed'])
        pc=meta['configurations'][name]; manifest=dict(project='QuantumMed AI',disease='alzheimers',configuration=name,
            selection_status='frozen',selected_at=now(),model=row['model'],seed=row['seed'],input_features=len(features),feature_columns=features,
            raw_feature_order=pc['raw_feature_order'],classification_threshold=THRESHOLD,checkpoint='selected_model.pth',checkpoint_sha256=row['checkpoint_sha256'],
            source_checkpoint=info(root,checkpoint),preprocessor=pc['artefacts']['preprocessor'],preprocessor_sha256=pc['artefacts']['preprocessor']['sha256'],
            experiment_config_sha256=config_hash,preprocessing_metadata_sha256=cfg['preprocessing_metadata_sha256'],source_hashes=cfg['source_hashes'],versions=cfg['versions'],
            train_sha256=cfg['data'][name]['train']['sha256'],validation_sha256=cfg['data'][name]['validation']['sha256'],
            split_sha256=meta['split_sha256'],test_dataset=pc['datasets']['test']['classical'],shared_initialisation_sha256=row['shared_initialisation_sha256'],
            model_family_statistics=stats,selection_rule=['mean ROC-AUC','mean sensitivity','mean F1','DNN on exact tie'],
            checkpoint_selection_rule='Closest validation ROC-AUC to family mean; lower seed on tie',
            selected_validation_metrics=row,best_classical_baseline_validation=baseline,best_epoch=row['best_epoch'],parameter_count=row['parameter_count'],quantum_parameters=row['quantum_parameters'],
            bootstrap_resamples=BOOTSTRAPS,bootstrap_seed=BOOTSTRAP_SEED,bootstrap_confidence_level=.95,target='Diagnosis',target_definition='Recorded synthetic Alzheimer diagnosis label',dataset_type=meta['dataset_type'],test_set_used_at_selection=False,research_only=True)
        model=load_frozen_model(root,manifest,checkpoint)
        p=predict_batches(model,partitions['validation'][0],torch.device('cpu'))
        np.testing.assert_allclose(p,pd.read_csv(run/'validation_predictions.csv').positive_probability,atol=1e-6,rtol=0)
        chosen[name]=(checkpoint,manifest)
    # Stage both configurations before publishing either; bundle is the completion marker.
    with tempfile.TemporaryDirectory(dir=final,prefix='.staging_') as tmp:
        stage=Path(tmp); bundle={}
        for name,(checkpoint,manifest) in chosen.items():
            directory=stage/name; directory.mkdir(); shutil.copyfile(checkpoint,directory/'selected_model.pth')
            if sha256(directory/'selected_model.pth')!=manifest['checkpoint_sha256']: raise RuntimeError('Copy integrity error')
            save_json(manifest,directory/'selection_manifest.json')
        for name in chosen:
            (stage/name).rename(final/name)
            bundle[name]=info(root,final/name/'selection_manifest.json')
        save_json(dict(status='frozen',created_at=now(),configurations=bundle,test_set_used_at_selection=False),final/'selection_bundle.json')
    for name,(_,m) in chosen.items(): print(f'{name}: {m["model"]}, seed {m["seed"]}, validation AUC={m["selected_validation_metrics"]["roc_auc"]:.4f}')
    print('Both models frozen. No test files opened.')

if __name__=='__main__': main()
