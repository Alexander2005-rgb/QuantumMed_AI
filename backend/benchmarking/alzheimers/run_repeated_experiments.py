"""Alzheimer's Phase 5.1: 20 validation-only paired neural training runs.
Run from project root. Completed runs are verified and reused on restart.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.ml.alzheimers.train_classical import (
    sha256, save_json, load_data, calculate_metrics, CONFIGS, TARGET, THRESHOLD, SEED)
from backend.ml.alzheimers.train_dnn import (
    set_seed, loaders, epoch_pass, predict_batches, EPOCHS, PATIENCE, BATCH_SIZE, LR, CPU_THREADS)
from backend.ml.alzheimers.classical_dnn import AlzheimersDNN, parameter_count
from backend.quantum_ml.alzheimers.hybrid_model import AlzheimersHybridClassifier, verify_initialisation

SEEDS = [11, 22, 33, 44, 55]
MODELS = ['classical_dnn', 'hybrid']
RESULTS = Path('research/results/alzheimers/benchmarking')
ARTIFACTS = Path('artifacts/alzheimers/benchmarking')
SOURCES = [
    'backend/ml/alzheimers/classical_dnn.py',
    'backend/ml/alzheimers/train_dnn.py',
    'backend/ml/alzheimers/train_classical.py',
    'backend/quantum_ml/alzheimers/hybrid_model.py',
    'backend/quantum_ml/alzheimers/qnn_model.py',
    'backend/benchmarking/alzheimers/run_repeated_experiments.py',
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def create_model(model_name, input_features, seed):
    set_seed(seed)
    if model_name == 'classical_dnn':
        return AlzheimersDNN(input_features)
    if model_name == 'hybrid':
        model = AlzheimersHybridClassifier(input_features)
        verify_initialisation(model, seed)
        return model
    raise ValueError(f'Unknown model: {model_name}')


def shared_initialisation_hash(model):
    digest = hashlib.sha256()
    for block in ['feature_extractor', 'classifier']:
        for name, tensor in getattr(model, block).state_dict().items():
            digest.update(f'{block}.{name}'.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_inputs(root):
    md = root/'datasets/metadata'
    meta = read_json(md/'alzheimers_preprocessing.json')
    split_path = md/'alzheimers_split_indices.json'
    if sha256(split_path) != meta['split_sha256']:
        raise RuntimeError('Reserved split hash mismatch')
    split = read_json(split_path)
    if (meta['target'] != TARGET or meta['preprocessing_fitted_on'] != 'train'
            or any(meta[k] is not False for k in ['test_used_for_fitting','test_used_for_model_selection','test_used_for_evaluation'])
            or split['test_status'] != 'reserved' or split['random_seed'] != SEED
            or split['dataset_sha256'] != meta['dataset_sha256']):
        raise RuntimeError('Preprocessing provenance mismatch')
    # Only saved index lists are inspected, never test feature/label files.
    ids = [split[f'{part}_indices'] for part in ['train','validation','test']]
    flat = [i for part in ids for i in part]
    if (any(type(i) is not int for i in flat) or sorted(flat) != list(range(sum(meta['samples'].values())))
            or any(len(part) != meta['samples'][name] for part,name in zip(ids,['train','validation','test']))):
        raise RuntimeError('Invalid reserved split indices')
    data = {name: load_data(root, meta, split, name) for name in CONFIGS}
    for part in ['train','validation']:
        a,b = (data[name][1][part] for name in CONFIGS)
        np.testing.assert_array_equal(a[1],b[1]); np.testing.assert_array_equal(a[2],b[2])
    return meta, data


def experiment_config(root, meta, epochs, mode):
    return dict(project='QuantumMed AI', disease='alzheimers', mode=mode,
        seeds=SEEDS, models=MODELS, configurations=list(CONFIGS), epochs=epochs,
        patience=PATIENCE, batch_size=BATCH_SIZE, learning_rate=LR, threshold=THRESHOLD,
        optimizer='Adam', loss='BCEWithLogitsLoss', checkpoint_rule='minimum validation loss',
        device='cpu', cpu_threads=CPU_THREADS, interop_threads=1, deterministic_algorithms=True,
        matched_initialisation=True, matched_batch_order=True, num_qubits=4, num_layers=2,
        quantum_device='default.qubit', shots=None, differentiation='backprop',
        preprocessing_metadata_sha256=sha256(root/'datasets/metadata/alzheimers_preprocessing.json'),
        split_sha256=meta['split_sha256'], dataset_sha256=meta['dataset_sha256'],
        data={name: dict(feature_columns=cfg['classical_feature_order'],
            train=cfg['datasets']['train']['classical'], validation=cfg['datasets']['validation']['classical'],
            preprocessor=cfg['artefacts']['preprocessor']) for name,cfg in meta['configurations'].items()},
        source_hashes={p:sha256(root/p) for p in SOURCES},
        versions={p:version(p) for p in ['torch','pennylane','numpy','pandas','scikit-learn','scipy','xgboost']},
        python_version=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
        test_set_used=False, research_only=True)


def run_paths(root, results, artifacts, name, model, seed):
    run = root/results/'runs'/name/f'{model}_seed_{seed}'
    ckpt = root/artifacts/name/f'{model}_seed_{seed}.pth'
    return run, ckpt


def verify_run(root, results, artifacts, name, model, seed, config_hash, data, features, epochs):
    run, ckpt = run_paths(root, results, artifacts, name, model, seed)
    row = read_json(run/'metrics.json')
    expected = dict(configuration=name, model=model, seed=seed, threshold=THRESHOLD,
                    test_set_used=False, experiment_config_sha256=config_hash,
                    train_samples=len(data['train'][1]), validation_samples=len(data['validation'][1]),
                    feature_count=len(features), parameter_count=len(features)*32+801+(4 if model=='hybrid' else 0),
                    quantum_parameters=24 if model=='hybrid' else 0)
    for key,value in expected.items():
        if row[key] != value:
            raise RuntimeError(f'Run metadata mismatch: {run}/{key}')
    for path,key in [(ckpt,'checkpoint_sha256'),(run/'training_history.csv','history_sha256'),
                     (run/'validation_predictions.csv','predictions_sha256')]:
        if sha256(path) != row[key]:
            raise RuntimeError(f'Run artefact changed: {path}')
    pred = pd.read_csv(run/'validation_predictions.csv', float_precision='round_trip')
    _, y, ids = data['validation']
    p = pred.positive_probability.to_numpy()
    np.testing.assert_array_equal(pred.sample_index, np.arange(len(y)))
    np.testing.assert_array_equal(pred.source_row_index,ids)
    np.testing.assert_array_equal(pred.actual,y)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise RuntimeError('Invalid saved scores')
    np.testing.assert_array_equal(pred.predicted, (p>=THRESHOLD).astype(int))
    for key,value in calculate_metrics(y,p).items():
        if not np.isclose(row[key],value,atol=1e-9,rtol=1e-8):
            raise RuntimeError(f'Metric mismatch: {run}/{key}')
    history = pd.read_csv(run/'training_history.csv')
    if not (1 <= row['best_epoch'] <= len(history) <= epochs == row['max_epochs'] and len(history)==row['epochs_completed']):
        raise RuntimeError('Invalid epoch history')
    np.testing.assert_array_equal(history.epoch,np.arange(1,len(history)+1))
    if row['best_epoch'] != int(history.validation_loss.idxmin())+1 or not np.isclose(row['validation_loss'],history.validation_loss.min(),atol=1e-6):
        raise RuntimeError('Best checkpoint loss mismatch')
    return row


def train_run(root, results, artifacts, name, model_name, seed, features, data, cfg, config_hash, epochs):
    run, ckpt = run_paths(root, results, artifacts, name, model_name, seed)
    if (run/'metrics.json').exists():
        row = verify_run(root,results,artifacts,name,model_name,seed,config_hash,data,features,epochs)
        print(f'Reusing verified run: {name}/{model_name}/{seed}',flush=True)
        return row
    run.mkdir(parents=True,exist_ok=True); ckpt.parent.mkdir(parents=True,exist_ok=True)
    device = torch.device('cpu')
    model = create_model(model_name,len(features),seed)
    initial_hash = shared_initialisation_hash(model)
    count = parameter_count(model)
    quantum = parameter_count(model.quantum_layer) if model_name=='hybrid' else 0
    if count != len(features)*32+801+(4 if model_name=='hybrid' else 0) or quantum != (24 if model_name=='hybrid' else 0):
        raise RuntimeError('Unexpected parameter count')
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=LR)
    batches = loaders(data,seed)
    history=[]; best_loss=float('inf'); best_epoch=stale=0
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        t=time.perf_counter()
        tr, tp, ty=epoch_pass(model,batches['train'],criterion,device,optimizer)
        vl, vp, vy=epoch_pass(model,batches['validation'],criterion,device)
        history.append(dict(epoch=epoch,train_loss=tr,validation_loss=vl,
            train_accuracy=float(((tp>=THRESHOLD)==ty).mean()),validation_accuracy=float(((vp>=THRESHOLD)==vy).mean()),
            validation_roc_auc=float(roc_auc_score(vy,vp)),epoch_time_seconds=time.perf_counter()-t))
        print(f'{name} | {model_name} | seed={seed} | {epoch}/{epochs} | loss={vl:.5f} | AUC={history[-1]["validation_roc_auc"]:.4f}',flush=True)
        if vl < best_loss:
            best_loss,best_epoch,stale=vl,epoch,0
            checkpoint=dict(model_name=model_name,configuration=name,seed=seed,input_features=len(features),
                feature_columns=features,model_state_dict=model.state_dict(),num_qubits=4 if quantum else 0,
                num_layers=2 if quantum else 0,best_epoch=epoch,validation_loss=vl,classification_threshold=THRESHOLD,
                parameter_count=count,quantum_parameters=quantum,shared_initialisation_sha256=initial_hash,
                experiment_config_sha256=config_hash,train_sha256=cfg['train']['sha256'],
                validation_sha256=cfg['validation']['sha256'],preprocessor_sha256=cfg['preprocessor']['sha256'],research_only=True)
            tmp=ckpt.with_suffix('.pth.tmp'); torch.save(checkpoint,tmp); tmp.replace(ckpt)
        else:
            stale+=1
            if stale>=PATIENCE: break
    training_seconds=time.perf_counter()-start
    checkpoint=torch.load(ckpt,map_location='cpu',weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    loss,p,y=epoch_pass(model,batches['validation'],criterion,device)
    X,expected,ids=data['validation']
    np.testing.assert_array_equal(y,expected)
    np.testing.assert_allclose(loss,best_loss,atol=1e-6)
    np.testing.assert_allclose(predict_batches(model,X,device),p,atol=1e-6,rtol=0)
    times=[]
    for _ in range(5):
        t=time.perf_counter(); predict_batches(model,X,device); times.append(time.perf_counter()-t)
    inference=float(np.median(times))
    # Calculate metrics in float64 from the exact values stored in the CSV.
    p=p.astype(np.float64)
    atomic_csv(pd.DataFrame(history),run/'training_history.csv')
    atomic_csv(pd.DataFrame(dict(sample_index=np.arange(len(y)),source_row_index=ids,actual=y,
                    predicted=(p>=THRESHOLD).astype(int),positive_probability=p)),run/'validation_predictions.csv')
    row=calculate_metrics(y,p)
    row.update(configuration=name,model=model_name,seed=seed,threshold=THRESHOLD,train_samples=len(data['train'][1]),
        validation_samples=len(y),feature_count=len(features),parameter_count=count,quantum_parameters=quantum,
        best_epoch=best_epoch,epochs_completed=len(history),max_epochs=epochs,validation_loss=loss,
        training_time_seconds=training_seconds,inference_time_seconds=inference,inference_ms_per_sample=1000*inference/len(y),
        shared_initialisation_sha256=initial_hash,experiment_config_sha256=config_hash,checkpoint_path=ckpt.relative_to(root).as_posix(),
        checkpoint_sha256=sha256(ckpt),history_sha256=sha256(run/'training_history.csv'),
        predictions_sha256=sha256(run/'validation_predictions.csv'),test_set_used=False,research_only=True)
    # Completion marker is written last. Interrupted runs are retrained from scratch.
    save_json(row,run/'metrics.json')
    return verify_run(root,results,artifacts,name,model_name,seed,config_hash,data,features,epochs)


def main(root=ROOT,argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='Two epochs per run, isolated output; not research results')
    args=parser.parse_args(argv); root=Path(root)
    if any((root/'artifacts/alzheimers/final_model').rglob('selection_manifest.json')):
        raise RuntimeError('Final model already frozen; do not restart development')
    torch.set_num_threads(CPU_THREADS); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    meta,data=load_inputs(root)
    mode='smoke' if args.smoke else 'full'
    results=RESULTS.with_name('benchmarking_smoke') if args.smoke else RESULTS
    artifacts=ARTIFACTS.with_name('benchmarking_smoke') if args.smoke else ARTIFACTS
    epochs=2 if args.smoke else EPOCHS
    out=root/results; out.mkdir(parents=True,exist_ok=True)
    cfg=experiment_config(root,meta,epochs,mode)
    cfg_path=out/'experiment_config.json'
    if cfg_path.exists():
        if read_json(cfg_path)!=cfg: raise RuntimeError('Experiment configuration changed; do not mix runs')
    else: save_json(cfg,cfg_path)
    config_hash=sha256(cfg_path)
    # Exclusive lock avoids simultaneous writers. After a crash, remove ONLY if no run is active.
    lock=out/'training.lock'
    with lock.open('x',encoding='utf-8') as f: f.write('Benchmark running\n')
    rows=[]
    try:
        for name,(features,partitions) in data.items():
            for seed in SEEDS:
                pair=[]
                for model in MODELS:
                    row=train_run(root,results,artifacts,name,model,seed,features,partitions,cfg['data'][name],config_hash,epochs)
                    pair.append(row); rows.append(row)
                    atomic_csv(pd.DataFrame(rows),out/'repeated_runs.csv')
                if pair[0]['shared_initialisation_sha256']!=pair[1]['shared_initialisation_sha256']:
                    raise RuntimeError('Shared initialisation mismatch')
        print(f'{len(rows)} runs verified; mode={mode}. Test files not opened.')
    finally: lock.unlink()


if __name__=='__main__': main()
