"""Phase 3.1: matched Alzheimer's QSVM / RBF SVM experiments (validation only)."""
import argparse
import hashlib
import json
import time
import sys
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (ConfusionMatrixDisplay, roc_curve,
                             precision_recall_curve, roc_auc_score, average_precision_score)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
# Reuse exactly the Phase 2.1 metric definitions and file helpers.
from backend.ml.alzheimers.train_classical import (calculate_metrics, sha256,
    save_json, verify_file, save_plot, probabilities, TARGET, SEED, THRESHOLD)
if __package__:
    from .qsvm_model import AlzheimersQSVM, FEATURES, validate_angles
else:
    from qsvm_model import AlzheimersQSVM, FEATURES, validate_angles

CONFIGS = ['full_assessment', 'reduced_screening']
SIZES = {'train': 200, 'validation': 100}


def load_data(root):
    md = root/'datasets/metadata'
    meta_path = md/'alzheimers_preprocessing.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    split_path = md/'alzheimers_split_indices.json'
    if sha256(split_path) != meta['split_sha256']:
        raise RuntimeError('Split integrity failed')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    if (meta['target'] != TARGET or meta['preprocessing_fitted_on'] != 'train'
        or any(meta[k] is not False for k in ['test_used_for_fitting','test_used_for_model_selection','test_used_for_evaluation'])
        or split['test_status'] != 'reserved' or split['random_seed'] != SEED
        or split['dataset_sha256'] != meta['dataset_sha256']):
        raise RuntimeError('Invalid preprocessing provenance')
    data = {}
    for config in CONFIGS:
        c = meta['configurations'][config]
        if (c['quantum_feature_order'] != FEATURES or c['quantum_feature_count'] != 4
                or any(c[k] != 'train' for k in ['preprocessing_fitted_on','pca_fitted_on','angle_scaler_fitted_on'])):
            raise ValueError(f'Unexpected quantum metadata: {config}')
        for item in c['artefacts'].values():
            verify_file(root, item)
        data[config] = {}
        for part in SIZES:
            info = c['datasets'][part]
            df = pd.read_csv(verify_file(root, info['quantum']))
            classical = pd.read_csv(verify_file(root, info['classical']))
            ids = np.asarray(split[f'{part}_indices'], dtype=np.int64)
            if (df.columns.tolist() != FEATURES + [TARGET] or len(df) != len(ids)
                    or len(df) != info['records'] or len(df) != meta['samples'][part]
                    or len(np.unique(ids)) != len(ids)
                    or not np.array_equal(df[TARGET], classical[TARGET])
                    or set(df[TARGET].unique()) != {0, 1}):
                raise ValueError(f'Schema or label alignment error: {config}/{part}')
            data[config][part] = (validate_angles(df[FEATURES]), df[TARGET].to_numpy(dtype=int), ids)
    for part in SIZES:
        for j in (1, 2):
            if not np.array_equal(data[CONFIGS[0]][part][j], data[CONFIGS[1]][part][j]):
                raise RuntimeError(f'Configuration alignment failed: {part}')
    if np.intersect1d(data[CONFIGS[0]]['train'][2], data[CONFIGS[0]]['validation'][2]).size:
        raise RuntimeError('Training and validation overlap')
    return meta, data, sha256(meta_path)


def choose_positions(y, size):
    if len(y) < size:
        raise ValueError(f'Need at least {size} records')
    if len(y) == size:
        positions = np.arange(len(y))
    else:
        positions, _ = train_test_split(np.arange(len(y)), train_size=size,
            stratify=y, random_state=SEED)
    positions = np.sort(positions)
    if set(np.unique(y[positions])) != {0,1}:
        raise ValueError('Both classes required in matched subset')
    return positions


def save_subsets(data, positions, out):
    result = {}
    for part, pos in positions.items():
        X, y, ids = data[part]
        X, y, ids = X[pos], y[pos], ids[pos]
        df = pd.DataFrame(X, columns=FEATURES)
        df.insert(0, 'source_row_index', ids)
        df.insert(0, 'partition_row_index', pos)
        df[TARGET] = y
        path = out/f'quantum_{part}_subset.csv'
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path), df, check_exact=False, atol=1e-12, rtol=1e-12)
        else:
            df.to_csv(path, index=False)
        # Fit on the exact persisted representation used by later experiments.
        stored = pd.read_csv(path)
        result[part] = (validate_angles(stored[FEATURES]), stored[TARGET].to_numpy(dtype=int),
                        stored['source_row_index'].to_numpy(dtype=int), pos, sha256(path))
    return result


def timed(call):
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def median_time(call, repeats=3):
    return float(np.median([timed(call)[1] for _ in range(repeats)]))


def train_configuration(root, config, data, positions, meta, meta_hash):
    out = root/'research/results/alzheimers/qsvm'/config
    art = root/'artifacts/alzheimers/quantum_models'/config
    for p in [out, art, out/'metrics', out/'predictions', out/'figures', out/'kernels']:
        p.mkdir(parents=True, exist_ok=True)
    subset = save_subsets(data, positions, out)
    X, y, _, _, train_hash = subset['train']
    V, actual, ids, val_pos, val_hash = subset['validation']
    provenance = {'preprocessing_metadata_sha256': meta_hash,
        'train_subset_sha256': train_hash, 'validation_subset_sha256': val_hash,
        'source_quantum_train_sha256': meta['configurations'][config]['datasets']['train']['quantum']['sha256'],
        'source_quantum_validation_sha256': meta['configurations'][config]['datasets']['validation']['quantum']['sha256']}
    print(f'\n{config}: fitting exact fidelity QSVM', flush=True)
    qsvm = AlzheimersQSVM(C=1., seed=SEED)
    _, qtrain = timed(lambda: qsvm.fit(X, y))
    val_kernel, kernel_seconds = timed(lambda: qsvm.prediction_kernel(V))
    q_scores = probabilities(qsvm.classifier, val_kernel)
    qtime = median_time(lambda: qsvm.predict_proba(V))
    np.save(out/'kernels/train_quantum_kernel.npy', qsvm.train_kernel)
    np.save(out/'kernels/validation_quantum_kernel.npy', val_kernel)
    qpath = art/'alzheimers_qsvm.joblib'
    qsvm.save(qpath, config, provenance)
    loaded = AlzheimersQSVM.load(qpath)
    np.testing.assert_allclose(loaded.predict_proba(V)[:,1], q_scores, atol=1e-7, rtol=0)
    (out/'feature_map.txt').write_text(str(qsvm.feature_map.decompose().draw(output='text')), encoding='utf-8')
    print(f'{config}: fitting matched classical RBF SVM', flush=True)
    svm = SVC(C=1., kernel='rbf', gamma='scale', probability=True, random_state=SEED, cache_size=500)
    _, ctrain = timed(lambda: svm.fit(X, y))
    c_scores = probabilities(svm, V)
    ctime = median_time(lambda: probabilities(svm, V))
    cpath = art/'matched_classical_svm.joblib'
    joblib.dump(svm, cpath)
    np.testing.assert_allclose(probabilities(joblib.load(cpath), V), c_scores, atol=1e-7, rtol=0)
    rows, score_map = [], {'qsvm': q_scores, 'matched_classical_svm': c_scores}
    for model, scores, train_time, infer_time, path in [
            ('qsvm', q_scores, qtrain, qtime, qpath),
            ('matched_classical_svm', c_scores, ctrain, ctime, cpath)]:
        if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1):
            raise ValueError('Invalid probabilities')
        pred = (scores >= THRESHOLD).astype(int)
        pred_path = out/'predictions'/f'{model}_predictions.csv'
        pd.DataFrame({'partition_row_index': val_pos,'source_row_index': ids,
                      'actual': actual,'predicted': pred,'positive_probability': scores}).to_csv(pred_path, index=False)
        row = calculate_metrics(actual, scores)
        row.update(configuration=config, model=model, seed=SEED, threshold=THRESHOLD,
                   feature_count=4, train_samples=len(X), validation_samples=len(V),
                   training_time_seconds=train_time, inference_time_seconds=infer_time,
                   inference_ms_per_sample=1000*infer_time/len(V),
                   model_sha256=sha256(path), predictions_sha256=sha256(pred_path),
                   test_set_used=False, research_only=True)
        save_json(row, out/'metrics'/f'{model}_metrics.json')
        rows.append(row)
        fig, ax = plt.subplots(figsize=(5,4))
        ConfusionMatrixDisplay.from_predictions(actual, pred, labels=[0,1], ax=ax, colorbar=False)
        ax.set_title(f'{model}: {config} validation')
        save_plot(fig, out/'figures'/f'{model}_confusion.png')
        print(f"{model}: AUC={row['roc_auc']:.4f} | F1={row['f1_score']:.4f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'qsvm_comparison.csv', index=False)
    for curve in ['roc','precision_recall']:
        fig, ax = plt.subplots(figsize=(7,5))
        for name, scores in score_map.items():
            if curve == 'roc':
                x, z, _ = roc_curve(actual, scores)
                label = f'{name} (AUC={roc_auc_score(actual,scores):.3f})'
            else:
                z, x, _ = precision_recall_curve(actual, scores)
                label = f'{name} (AP={average_precision_score(actual,scores):.3f})'
            ax.plot(x,z,label=label)
        if curve == 'roc':
            ax.plot([0,1],[0,1],'--',label='Chance')
            ax.set(xlabel='False positive rate',ylabel='True positive rate')
        else:
            ax.axhline(actual.mean(),linestyle='--',label='Positive-label prevalence')
            ax.set(xlabel='Recall',ylabel='Precision')
        ax.set_title(f'{config}: matched validation {curve}')
        ax.legend(fontsize=8)
        save_plot(fig,out/'figures'/f'{curve}_comparison.png')
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(qsvm.train_kernel,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    fig.colorbar(im,ax=ax,label='Fidelity')
    ax.set(xlabel='Training subset index',ylabel='Training subset index',title='Quantum training kernel')
    save_plot(fig,out/'figures/quantum_kernel_heatmap.png')
    fig,ax=plt.subplots(figsize=(9,5))
    frame.set_index('model')[['accuracy','balanced_accuracy','f1_score','roc_auc']].T.plot.bar(ax=ax,rot=15)
    ax.set(ylim=(0,1.05),ylabel='Validation score',title=config)
    save_plot(fig,out/'figures/metric_comparison.png')
    save_json({'configuration':config, **provenance, 'feature_columns':FEATURES,
        'num_qubits':4,'reps':2,'entanglement':'linear','shots':None,'kernel':'FidelityStatevectorKernel',
        'seed':SEED,'C':1.0,'threshold':THRESHOLD,'classical_gamma':'scale',
        'train_samples':len(X),'validation_samples':len(V),
        'train_kernel_shape':list(qsvm.train_kernel.shape),'validation_kernel_shape':list(val_kernel.shape),
        'train_kernel_sha256':sha256(out/'kernels/train_quantum_kernel.npy'),
        'validation_kernel_sha256':sha256(out/'kernels/validation_quantum_kernel.npy'),
        'validation_kernel_seconds':kernel_seconds,
        'timing_note':'Training includes kernel computation for QSVM; inference median of three warmed full-subset calls including prediction kernel computation; batch throughput, not single-record latency.',
        'models': {p.stem: {'path':p.relative_to(root).as_posix(),'sha256':sha256(p)} for p in [qpath,cpath]},
        'versions':{p:version(p) for p in ['qiskit','qiskit-machine-learning','numpy','pandas','scikit-learn','joblib']},
        'source_hashes':{'qsvm_model':sha256(Path(__file__).with_name('qsvm_model.py')),'train_qsvm':sha256(__file__)},
        'test_set_used':False,'research_only':True},out/'experiment_metadata.json')
    return frame


def main(root=ROOT, argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite',action='store_true',help='Rerun QSVM only before downstream quantum training or final selection')
    args=parser.parse_args(argv)
    root=Path(root)
    if any((root/'artifacts/alzheimers/final_model').rglob('selection_manifest.json')):
        raise RuntimeError('Final model already frozen')
    for downstream in ['vqc','qnn']:
        if any((root/'research/results/alzheimers'/downstream).rglob('experiment_metadata.json')):
            raise RuntimeError('Downstream matched quantum experiments already exist')
    out=root/'research/results/alzheimers/qsvm'
    for config in CONFIGS:
        if (out/config/'experiment_metadata.json').exists() and not args.overwrite:
            raise RuntimeError('Completed QSVM experiment exists; use --overwrite only for intentional pre-selection rerun')
    meta,data,meta_hash=load_data(root)
    positions={p:choose_positions(data[CONFIGS[0]][p][1], n) for p,n in SIZES.items()}
    out.mkdir(parents=True,exist_ok=True)
    manifest={'seed':SEED,'preprocessing_metadata_sha256':meta_hash,
        'partition_row_indices':{p:a.tolist() for p,a in positions.items()},
        'source_row_indices':{p:data[CONFIGS[0]][p][2][a].tolist() for p,a in positions.items()},
        'test_set_used':False}
    path=out/'matched_subset_indices.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('Frozen matched subset differs; do not resample')
    else:
        save_json(manifest,path)
    print('Both configurations and reserved split verified. Test files not opened.',flush=True)
    rows=[train_configuration(root,c,data[c],positions,meta,meta_hash) for c in CONFIGS]
    frame=pd.concat(rows,ignore_index=True)
    frame.to_csv(out/'all_qsvm_results.csv',index=False)
    pivot=frame.pivot(index='configuration',columns='model',values='roc_auc')
    pivot['qsvm_minus_matched_classical_svm']=pivot['qsvm']-pivot['matched_classical_svm']
    pivot.to_csv(out/'paired_roc_auc_differences.csv')
    fig,ax=plt.subplots(figsize=(8,5))
    pivot[['qsvm','matched_classical_svm']].plot.bar(ax=ax,rot=0)
    ax.set(ylim=(0,1.05),ylabel='Validation ROC-AUC',title='Matched four-feature experiments')
    save_plot(fig,out/'roc_auc_comparison.png')
    print(frame[['configuration','model','accuracy','f1_score','roc_auc']].to_string(index=False))
    print('Phase 3 Step 1 completed. Test files were not opened.')


if __name__ == '__main__':
    main()
