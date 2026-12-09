"""QuantumMed AI: Alzheimer's Phase 2.1, validation-only classical baselines."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, matthews_corrcoef,
    brier_score_loss, confusion_matrix, ConfusionMatrixDisplay, roc_curve,
    precision_recall_curve,
)
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[3]
SEED = 42
TARGET = 'Diagnosis'
THRESHOLD = 0.5
CONFIGS = {'full_assessment': 38, 'reduced_screening': 28}
MODELS = ['logistic_regression', 'random_forest', 'svm', 'xgboost']
LABELS = ['Logistic Regression', 'Random Forest', 'RBF SVM', 'XGBoost']
SCORES = ['accuracy', 'balanced_accuracy', 'precision', 'sensitivity',
          'specificity', 'f1_score', 'roc_auc', 'average_precision', 'mcc', 'brier_score']
RANK = ['roc_auc', 'balanced_accuracy', 'sensitivity', 'f1_score']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(data, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def verify_file(root, info):
    path = root / info['path']
    if sha256(path) != info['sha256']:
        raise RuntimeError(f'File integrity failed: {path}')
    return path


def load_data(root, meta, split, name):
    config = meta['configurations'][name]
    features = config['classical_feature_order']
    if (len(features) != CONFIGS[name] or len(set(features)) != len(features)
            or config['classical_feature_count'] != len(features)
            or set(features) & {TARGET, 'PatientID', 'DoctorInCharge'}
            or config['preprocessing_fitted_on'] != 'train'):
        raise ValueError(f'Invalid feature configuration: {name}')
    verify_file(root, config['artefacts']['preprocessor'])
    data = {}
    for partition in ['train', 'validation']:
        info = config['datasets'][partition]
        path = verify_file(root, info['classical'])
        df = pd.read_csv(path)
        ids = np.asarray(split[f'{partition}_indices'], dtype=np.int64)
        if (df.columns.tolist() != features + [TARGET]
                or len(df) != meta['samples'][partition]
                or len(df) != info['records'] or len(df) != len(ids)):
            raise ValueError(f'Dataset schema/count mismatch: {name}/{partition}')
        X = df[features].to_numpy(dtype=np.float32)
        y = df[TARGET].to_numpy()
        if not np.isfinite(X).all() or set(np.unique(y)) != {0, 1}:
            raise ValueError(f'Invalid features or labels: {path}')
        data[partition] = (X, y.astype(int), ids)
    return features, data


def build_models():
    return {
        'logistic_regression': LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs', random_state=SEED),
        'random_forest': RandomForestClassifier(n_estimators=200, max_depth=12,
            min_samples_leaf=3, random_state=SEED, n_jobs=2),
        'svm': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True,
                   random_state=SEED, cache_size=500),
        'xgboost': XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, objective='binary:logistic',
            eval_metric='logloss', tree_method='hist', random_state=SEED, n_jobs=2),
    }


def calculate_metrics(y, scores):
    pred = (scores >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'sensitivity': float(recall_score(y, pred, zero_division=0)),
        'specificity': float(tn / (tn + fp)),
        'f1_score': float(f1_score(y, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, scores)),
        'average_precision': float(average_precision_score(y, scores)),
        'mcc': float(matthews_corrcoef(y, pred)),
        'brier_score': float(brier_score_loss(y, scores)),
        'true_negative': int(tn), 'false_positive': int(fp),
        'false_negative': int(fn), 'true_positive': int(tp),
    }


def probabilities(model, X):
    classes = np.asarray(model.classes_)
    if set(classes.tolist()) != {0, 1}:
        raise ValueError('Unexpected estimator classes')
    scores = model.predict_proba(X)[:, np.flatnonzero(classes == 1)[0]]
    if (not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError('Invalid positive-class probabilities')
    return scores


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def train_configuration(root, meta, config_name, features, data):
    out = root / 'research/results/alzheimers/classical' / config_name
    artifacts = root / 'artifacts/alzheimers/classical_models' / config_name
    for path in [out, out/'figures', out/'metrics', out/'predictions', artifacts]:
        path.mkdir(parents=True, exist_ok=True)
    X_train, y_train, _ = data['train']
    X_val, y_val, val_ids = data['validation']
    records, predictions, model_hashes = [], {}, {}
    for name, model in build_models().items():
        print(f'\n{config_name} | {name}: training', flush=True)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start
        scores = probabilities(model, X_val)
        # Warmed full-validation batch timing, median of five calls.
        times = []
        for _ in range(5):
            start = time.perf_counter()
            probabilities(model, X_val)
            times.append(time.perf_counter() - start)
        inference_seconds = float(np.median(times))
        metrics = calculate_metrics(y_val, scores)
        path = artifacts / f'{name}.joblib'
        joblib.dump(model, path)
        model_hashes[name] = {'path': path.relative_to(root).as_posix(), 'sha256': sha256(path)}
        loaded = joblib.load(path)
        np.testing.assert_allclose(probabilities(loaded, X_val), scores, atol=1e-7, rtol=0)
        pred = (scores >= THRESHOLD).astype(int)
        frame = pd.DataFrame({'sample_index': np.arange(len(y_val)),
                              'source_row_index': val_ids, 'actual': y_val,
                              'predicted': pred, 'positive_probability': scores})
        pred_path = out/'predictions'/f'{name}_predictions.csv'
        frame.to_csv(pred_path, index=False)
        predictions[name] = scores
        metrics.update({'configuration': config_name, 'model': name, 'seed': SEED,
            'threshold': THRESHOLD, 'train_samples': len(y_train), 'validation_samples': len(y_val),
            'feature_count': len(features), 'training_time_seconds': train_seconds,
            'inference_time_seconds': inference_seconds,
            'inference_ms_per_sample': 1000 * inference_seconds / len(y_val),
            'model_sha256': model_hashes[name]['sha256'], 'predictions_sha256': sha256(pred_path),
            'test_set_used': False, 'research_only': True})
        save_json(metrics, out/'metrics'/f'{name}_metrics.json')
        records.append(metrics)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y_val, pred, labels=[0, 1],
            display_labels=['Negative', 'Positive'], ax=ax, colorbar=False)
        ax.set_title(f'{name} – validation')
        save_plot(fig, out/'figures'/f'{name}_confusion_matrix.png')
        print(f"ROC-AUC={metrics['roc_auc']:.4f} | F1={metrics['f1_score']:.4f} | accuracy={metrics['accuracy']:.4f}", flush=True)

    results = pd.DataFrame(records).sort_values(RANK, ascending=False, kind='stable')
    results.to_csv(out/'classical_model_results.csv', index=False)
    for curve in ['roc', 'precision_recall']:
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, scores in predictions.items():
            if curve == 'roc':
                x, y, _ = roc_curve(y_val, scores)
                label = f'{name} (AUC={roc_auc_score(y_val, scores):.3f})'
            else:
                y, x, _ = precision_recall_curve(y_val, scores)
                label = f'{name} (AP={average_precision_score(y_val, scores):.3f})'
            ax.plot(x, y, label=label)
        if curve == 'roc':
            ax.plot([0, 1], [0, 1], '--', label='Chance')
            ax.set(xlabel='False positive rate', ylabel='True positive rate')
        else:
            ax.axhline(y_val.mean(), linestyle='--', label='Positive-label prevalence')
            ax.set(xlabel='Recall', ylabel='Precision')
        ax.set_title(f'{config_name}: validation {curve}')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        save_plot(fig, out/'figures'/f'{curve}_comparison.png')
    fig, ax = plt.subplots(figsize=(10, 5))
    results.set_index('model')[['accuracy', 'balanced_accuracy', 'f1_score', 'roc_auc']].plot.bar(ax=ax, rot=15)
    ax.set(ylim=(0, 1.05), ylabel='Validation score', title=config_name)
    save_plot(fig, out/'figures'/'metric_comparison.png')
    config = meta['configurations'][config_name]
    save_json({'configuration': config_name, 'feature_columns': features, 'target': TARGET,
        'seed': SEED, 'classification_threshold': THRESHOLD,
        'preprocessor': config['artefacts']['preprocessor'], 'models': model_hashes,
        'train_dataset': config['datasets']['train']['classical'],
        'validation_dataset': config['datasets']['validation']['classical'],
        'preprocessing_metadata_sha256': sha256(root/'datasets/metadata/alzheimers_preprocessing.json'),
        'training_source_sha256': sha256(__file__),
        'versions': {p: version(p) for p in ['numpy','pandas','scikit-learn','xgboost','joblib','matplotlib']},
        'test_set_used': False, 'research_only': True}, artifacts/'model_metadata.json')
    return results


def compare(root, results):
    out = root/'research/results/alzheimers/classical/comparison'
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out/'all_classical_results.csv', index=False)
    rows = []
    for name in MODELS:
        a = results.loc[(results.configuration == 'full_assessment') & (results.model == name)].iloc[0]
        b = results.loc[(results.configuration == 'reduced_screening') & (results.model == name)].iloc[0]
        for metric in SCORES + ['training_time_seconds', 'inference_ms_per_sample']:
            rows.append({'model': name, 'metric': metric, 'full_assessment': a[metric],
                         'reduced_screening': b[metric], 'full_minus_reduced': a[metric]-b[metric]})
    pd.DataFrame(rows).to_csv(out/'feature_configuration_comparison.csv', index=False)
    for metric in ['roc_auc', 'balanced_accuracy', 'f1_score', 'sensitivity', 'specificity', 'training_time_seconds']:
        pivot = results.pivot(index='model', columns='configuration', values=metric).loc[MODELS, list(CONFIGS)]
        fig, ax = plt.subplots(figsize=(9, 5))
        pivot.plot.bar(ax=ax, rot=15)
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=15)
        ax.set_ylabel(metric)
        if metric != 'training_time_seconds':
            ax.set_ylim(0, 1.05)
        ax.set_title(f'Full versus reduced – {metric}')
        save_plot(fig, out/f'{metric}_comparison.png')
    print('\nVALIDATION RESULTS (not test results)')
    print(results[['configuration','model','accuracy','balanced_accuracy','sensitivity','f1_score','roc_auc']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    for name in CONFIGS:
        top = results[results.configuration == name].sort_values(RANK, ascending=False).iloc[0]
        print(f"Best validation baseline ({name}): {top.model} | ROC-AUC={top.roc_auc:.4f}")


def main(root=ROOT, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true', help='Replace Phase 2.1 outputs only, before final model selection')
    args = parser.parse_args(argv)
    root = Path(root)
    meta_dir = root/'datasets/metadata'
    meta = json.loads((meta_dir/'alzheimers_preprocessing.json').read_text(encoding='utf-8'))
    split_path = meta_dir/'alzheimers_split_indices.json'
    if sha256(split_path) != meta['split_sha256']:
        raise RuntimeError('Reserved split integrity failed')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    if (meta['target'] != TARGET or meta['preprocessing_fitted_on'] != 'train'
            or any(meta[k] is not False for k in ['test_used_for_fitting', 'test_used_for_model_selection', 'test_used_for_evaluation'])
            or split['test_status'] != 'reserved' or split['random_seed'] != SEED
            or split['dataset_sha256'] != meta['dataset_sha256']):
        raise RuntimeError('Invalid preprocessing provenance')
    if any((root/'artifacts/alzheimers/final_model').rglob('selection_manifest.json')):
        raise RuntimeError('A final model has been selected. Do not restart baseline development.')
    for name in CONFIGS:
        marker = root/'artifacts/alzheimers/classical_models'/name/'model_metadata.json'
        if marker.exists() and not args.overwrite:
            raise RuntimeError(f'Completed baseline exists: {marker}. Use --overwrite only for intentional reruns before model selection.')
    data = {name: load_data(root, meta, split, name) for name in CONFIGS}
    # Match the label sequence and raw-row positions in both feature configurations.
    for partition in ['train', 'validation']:
        _, y1, ids1 = data['full_assessment'][1][partition]
        _, y2, ids2 = data['reduced_screening'][1][partition]
        if not np.array_equal(y1, y2) or not np.array_equal(ids1, ids2):
            raise RuntimeError(f'Configuration alignment failed: {partition}')
    print('Dataset integrity and configuration alignment verified.')
    results = [train_configuration(root, meta, name, *data[name]) for name in CONFIGS]
    compare(root, pd.concat(results, ignore_index=True))
    print('\nPhase 2 Step 1 completed. Test files were not opened.')


if __name__ == '__main__':
    main()
