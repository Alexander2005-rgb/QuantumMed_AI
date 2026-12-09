"""Phase 2.2: train Alzheimer's DNNs and compare with Phase 2.1 baselines.
Run from project root: python backend/ml/alzheimers/train_dnn.py
"""
import argparse
import json
import random
import time
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             ConfusionMatrixDisplay)

if __package__:
    from .classical_dnn import AlzheimersDNN, parameter_count
    from .train_classical import (sha256, save_json, verify_file, load_data,
        calculate_metrics, save_plot, CONFIGS, MODELS, RANK, TARGET, SEED, THRESHOLD)
else:
    from classical_dnn import AlzheimersDNN, parameter_count
    from train_classical import (sha256, save_json, verify_file, load_data,
        calculate_metrics, save_plot, CONFIGS, MODELS, RANK, TARGET, SEED, THRESHOLD)

ROOT = Path(__file__).resolve().parents[3]
EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 32
LR = 0.001
CPU_THREADS = 2
MODEL_NAME = 'classical_dnn'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loaders(data, seed):
    result = {}
    for name in ['train', 'validation']:
        X, y, _ = data[name]
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)))
        result[name] = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=name == 'train',
            generator=torch.Generator().manual_seed(seed), num_workers=0)
    return result


def epoch_pass(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, count = 0., 0
    scores, labels = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            if training:
                loss.backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise RuntimeError('Invalid gradient')
                optimizer.step()
            loss_sum += float(loss.detach().item()) * len(y)
            count += len(y)
            scores.append(torch.sigmoid(logits.detach()).cpu().numpy())
            labels.append(y.detach().cpu().numpy())
    return loss_sum/count, np.concatenate(scores), np.concatenate(labels).astype(int)


@torch.no_grad()
def predict_batches(model, X, device):
    model.eval()
    return np.concatenate([torch.sigmoid(model(batch.to(device))).cpu().numpy()
        for batch in torch.from_numpy(X).split(BATCH_SIZE)])


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def check_baselines(root, name, features, data, meta):
    """Use actual Phase 2.1 predictions, not invented metric rows."""
    base = root/'research/results/alzheimers/classical'/name
    artifact_dir = root/'artifacts/alzheimers/classical_models'/name
    bm = json.loads((artifact_dir/'model_metadata.json').read_text(encoding='utf-8'))
    cfg = meta['configurations'][name]
    if (bm['configuration'] != name or bm['feature_columns'] != features or
        bm['train_dataset'] != cfg['datasets']['train']['classical'] or
        bm['validation_dataset'] != cfg['datasets']['validation']['classical'] or
        bm['preprocessor'] != cfg['artefacts']['preprocessor'] or
        bm['classification_threshold'] != THRESHOLD or bm['test_set_used'] is not False or
        bm['preprocessing_metadata_sha256'] != sha256(root/'datasets/metadata/alzheimers_preprocessing.json')):
        raise RuntimeError(f'Baseline provenance mismatch: {name}')
    _, y, ids = data['validation']
    rows, preds = [], {}
    for model in MODELS:
        row = json.loads((base/'metrics'/f'{model}_metrics.json').read_text(encoding='utf-8'))
        path = base/'predictions'/f'{model}_predictions.csv'
        verify_file(root, bm['models'][model])
        if (sha256(path) != row['predictions_sha256'] or row['model_sha256'] != bm['models'][model]['sha256'] or
            row['model'] != model or row['configuration'] != name or row['threshold'] != THRESHOLD or
            row['test_set_used'] is not False or row['feature_count'] != len(features) or
            row['train_samples'] != len(data['train'][1]) or row['validation_samples'] != len(y)):
            raise RuntimeError(f'Baseline metric provenance mismatch: {name}/{model}')
        pred = pd.read_csv(path)
        p = pred.positive_probability.to_numpy()
        if (not np.array_equal(pred.source_row_index.to_numpy(), ids) or
            not np.array_equal(pred.sample_index.to_numpy(), np.arange(len(y))) or
            not np.array_equal(pred.actual.to_numpy(), y) or not np.isfinite(p).all() or
            np.any((p < 0) | (p > 1)) or
            not np.array_equal(pred.predicted.to_numpy(), (p >= THRESHOLD).astype(int))):
            raise RuntimeError(f'Baseline prediction alignment failed: {name}/{model}')
        for metric, value in calculate_metrics(y, p).items():
            if not np.isclose(row[metric], value, atol=1e-7, rtol=1e-6):
                raise RuntimeError(f'Baseline metric does not reproduce: {name}/{model}/{metric}')
        rows.append(row)
        preds[model] = p
    return rows, preds


def train_one(root, name, features, data, meta, device, max_epochs=EPOCHS):
    out = root/'research/results/alzheimers/dnn'/name
    artifacts = root/'artifacts/alzheimers/classical_models'/name
    for directory in [out, out/'figures', artifacts]:
        directory.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    model = AlzheimersDNN(len(features)).to(device)
    count = parameter_count(model)
    assert count == {'full_assessment': 2017, 'reduced_screening': 1697}[name]
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    batches = loaders(data, SEED)
    cfg = meta['configurations'][name]
    checkpoint_path = artifacts/'classical_dnn_best.pth'
    best_loss, best_epoch, stale = float('inf'), 0, 0
    history = []
    sync(device)
    start = time.perf_counter()
    for epoch in range(1, max_epochs+1):
        t = time.perf_counter()
        tr_loss, tr_p, tr_y = epoch_pass(model, batches['train'], criterion, device, optimizer)
        va_loss, va_p, va_y = epoch_pass(model, batches['validation'], criterion, device)
        sync(device)
        history.append(dict(epoch=epoch, train_loss=tr_loss, validation_loss=va_loss,
            train_accuracy=float(((tr_p >= THRESHOLD)==tr_y).mean()),
            validation_accuracy=float(((va_p >= THRESHOLD)==va_y).mean()),
            validation_roc_auc=float(roc_auc_score(va_y, va_p)), epoch_time_seconds=time.perf_counter()-t))
        print(f'{name} | epoch {epoch}/{max_epochs} | train={tr_loss:.4f} | val={va_loss:.4f} | AUC={history[-1]["validation_roc_auc"]:.4f}', flush=True)
        if va_loss < best_loss:
            best_loss, best_epoch, stale = va_loss, epoch, 0
            checkpoint = {'model_name': MODEL_NAME, 'configuration': name,
                'model_state_dict': model.state_dict(), 'input_features': len(features),
                'feature_columns': features, 'best_epoch': best_epoch, 'validation_loss': best_loss,
                'classification_threshold': THRESHOLD, 'parameter_count': count, 'seed': SEED,
                'train_sha256': cfg['datasets']['train']['classical']['sha256'],
                'validation_sha256': cfg['datasets']['validation']['classical']['sha256'],
                'preprocessor_sha256': cfg['artefacts']['preprocessor']['sha256'],
                'torch_version': str(torch.__version__), 'research_only': True}
            tmp = checkpoint_path.with_suffix('.pth.tmp')
            torch.save(checkpoint, tmp)
            tmp.replace(checkpoint_path)
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f'Early stopping at epoch {epoch}; best epoch {best_epoch}')
                break
    sync(device)
    train_seconds = time.perf_counter()-start
    pd.DataFrame(history).to_csv(out/'training_history.csv', index=False)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    val_loss, p, y = epoch_pass(model, batches['validation'], criterion, device)
    X_val, expected_y, ids = data['validation']
    np.testing.assert_array_equal(y, expected_y)
    if not np.isclose(val_loss, best_loss, atol=1e-6):
        raise RuntimeError('Reloaded checkpoint loss mismatch')
    np.testing.assert_allclose(predict_batches(model, X_val, device), p, atol=1e-6, rtol=0)
    times = []
    for _ in range(5):
        sync(device)
        t = time.perf_counter()
        predict_batches(model, X_val, device)
        sync(device)
        times.append(time.perf_counter()-t)
    inference_seconds = float(np.median(times))
    prediction_path = out/'validation_predictions.csv'
    pd.DataFrame({'sample_index': np.arange(len(y)), 'source_row_index': ids, 'actual': y,
        'predicted': (p >= THRESHOLD).astype(int), 'positive_probability': p}).to_csv(prediction_path,index=False)
    metrics = calculate_metrics(y,p)
    metrics.update(configuration=name, model=MODEL_NAME, seed=SEED, threshold=THRESHOLD,
        train_samples=len(data['train'][1]), validation_samples=len(y), feature_count=len(features),
        parameter_count=count, best_epoch=best_epoch, epochs_completed=len(history), validation_loss=val_loss,
        training_time_seconds=train_seconds, inference_time_seconds=inference_seconds,
        inference_ms_per_sample=1000*inference_seconds/len(y), device=str(device),
        checkpoint_sha256=sha256(checkpoint_path), predictions_sha256=sha256(prediction_path),
        test_set_used=False, research_only=True)
    save_json(metrics, out/'validation_metrics.json')
    h = pd.DataFrame(history)
    for metric in ['loss','accuracy']:
        fig, ax = plt.subplots(figsize=(8,5))
        ax.plot(h.epoch,h[f'train_{metric}'],label='Train (during updates)')
        ax.plot(h.epoch,h[f'validation_{metric}'],label='Validation')
        ax.axvline(best_epoch,linestyle='--',label='Best validation loss')
        ax.set(xlabel='Epoch',ylabel=metric,title=f'{name}: {metric}')
        ax.legend(); ax.grid(alpha=.25)
        save_plot(fig,out/'figures'/f'training_{metric}.png')
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(h.epoch,h.validation_roc_auc)
    ax.axvline(best_epoch,linestyle='--',label='Selected epoch'); ax.legend()
    ax.set(xlabel='Epoch',ylabel='ROC-AUC',title=f'{name}: validation ROC-AUC',ylim=(0,1.02))
    save_plot(fig,out/'figures'/'validation_roc_auc.png')
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(y,(p>=THRESHOLD).astype(int),labels=[0,1],ax=ax,colorbar=False)
    ax.set_title(f'{name}: validation confusion matrix'); save_plot(fig,out/'figures'/'confusion_matrix.png')
    save_json({'configuration':name,'model':MODEL_NAME,'architecture':'input-32-16-8-4-4-8-1',
        'feature_columns':features,'checkpoint':{'path':checkpoint_path.relative_to(root).as_posix(),'sha256':sha256(checkpoint_path)},
        'preprocessor':cfg['artefacts']['preprocessor'],'train_dataset':cfg['datasets']['train']['classical'],
        'validation_dataset':cfg['datasets']['validation']['classical'], 'seed':SEED,'batch_size':BATCH_SIZE,
        'max_epochs':max_epochs,'patience':PATIENCE,'learning_rate':LR,'optimizer':'Adam',
        'loss':'BCEWithLogitsLoss','selection_criterion':'minimum validation loss','threshold':THRESHOLD,
        'device':str(device),'cpu_threads':torch.get_num_threads(),'platform':platform.platform(),
        'versions':{k:version(k) for k in ['torch','numpy','pandas','scikit-learn','matplotlib']},
        'training_source_sha256':sha256(__file__),'architecture_source_sha256':sha256(Path(__file__).with_name('classical_dnn.py')),
        'test_set_used':False,'research_only':True},out/'experiment_metadata.json')
    return metrics,p


def comparison(root,name,y,baseline,dnn):
    out=root/'research/results/alzheimers/dnn'/name
    rows,predictions=baseline
    row,p=dnn
    predictions={**predictions,MODEL_NAME:p}
    table=pd.DataFrame([*rows,row]).sort_values(RANK,ascending=False,kind='stable')
    table.to_csv(out/'model_comparison.csv',index=False)
    for kind in ['roc','precision_recall']:
        fig,ax=plt.subplots(figsize=(8,6))
        for model,p in predictions.items():
            if kind=='roc':
                x,z,_=roc_curve(y,p); label=f'{model} (AUC={roc_auc_score(y,p):.3f})'
            else:
                z,x,_=precision_recall_curve(y,p); label=model
            ax.plot(x,z,label=label)
        if kind=='roc':
            ax.plot([0,1],[0,1],'--'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else:
            ax.axhline(y.mean(),linestyle='--'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.set_title(f'{name}: validation {kind} comparison'); ax.legend(fontsize=8); ax.grid(alpha=.2)
        save_plot(fig,out/'figures'/f'{kind}_comparison.png')
    fig,ax=plt.subplots(figsize=(10,5)); table.set_index('model')[['accuracy','balanced_accuracy','sensitivity','f1_score','roc_auc']].plot.bar(ax=ax,rot=15)
    ax.set(ylim=(0,1.05),ylabel='Validation score',title=f'{name}: classical baselines and DNN')
    save_plot(fig,out/'figures'/'metric_comparison.png')
    return table


def main(root=ROOT,argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--overwrite',action='store_true',help='Replace Phase 2.2 outputs only, before final selection')
    args=parser.parse_args(argv); root=Path(root)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu')
    device=torch.device(args.device)
    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    # CUDA deterministic matmul may require CUBLAS_WORKSPACE_CONFIG set before launch.
    meta_dir=root/'datasets/metadata'
    meta=json.loads((meta_dir/'alzheimers_preprocessing.json').read_text(encoding='utf-8'))
    split_path=meta_dir/'alzheimers_split_indices.json'
    if sha256(split_path)!=meta['split_sha256']: raise RuntimeError('Split integrity failed')
    split=json.loads(split_path.read_text(encoding='utf-8'))
    if (meta['target']!=TARGET or meta['preprocessing_fitted_on']!='train' or
        any(meta[k] is not False for k in ['test_used_for_fitting','test_used_for_model_selection','test_used_for_evaluation']) or
        split['test_status']!='reserved' or split['random_seed']!=SEED or split['dataset_sha256']!=meta['dataset_sha256']):
        raise RuntimeError('Invalid preprocessing provenance')
    if any((root/'artifacts/alzheimers/final_model').rglob('selection_manifest.json')):
        raise RuntimeError('Final model already selected; do not restart development')
    for name in CONFIGS:
        marker=root/'research/results/alzheimers/dnn'/name/'experiment_metadata.json'
        if marker.exists() and not args.overwrite: raise RuntimeError(f'Existing DNN experiment: {marker}; use --overwrite only for intentional reruns')
    data={name:load_data(root,meta,split,name) for name in CONFIGS}
    for part in ['train','validation']:
        a,b=(data[name][1][part] for name in CONFIGS)
        np.testing.assert_array_equal(a[1],b[1]); np.testing.assert_array_equal(a[2],b[2])
    baselines={name:check_baselines(root,name,*data[name],meta) for name in CONFIGS}
    print('Dataset and all eight baseline results verified. Test files not opened.')
    tables=[]
    for name in CONFIGS:
        features,partitions=data[name]
        dnn=train_one(root,name,features,partitions,meta,device)
        tables.append(comparison(root,name,partitions['validation'][1],baselines[name],dnn))
    all_results=pd.concat(tables,ignore_index=True)
    out=root/'research/results/alzheimers/dnn/comparison'; out.mkdir(parents=True,exist_ok=True)
    all_results.to_csv(out/'all_classical_and_dnn_results.csv',index=False)
    for metric in ['roc_auc','balanced_accuracy','f1_score','sensitivity','specificity','brier_score']:
        fig,ax=plt.subplots(figsize=(10,5)); all_results.pivot(index='model',columns='configuration',values=metric).plot.bar(ax=ax,rot=15)
        ax.set(ylabel=metric,title=f'Full versus reduced: validation {metric}')
        save_plot(fig,out/f'{metric}_comparison.png')
    print(all_results[['configuration','model','accuracy','balanced_accuracy','sensitivity','f1_score','roc_auc']].to_string(index=False))
    print('Phase 2 Step 2 completed. Test files were not opened.')


if __name__=='__main__':
    main()
