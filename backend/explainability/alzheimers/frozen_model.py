"""Read-only Alzheimer's inference for Phase 6 and later APIs."""
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from threading import RLock

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIGS = ('full_assessment', 'reduced_screening')
RAW_COUNTS = dict(full_assessment=32, reduced_screening=22)
ENCODED_COUNTS = dict(full_assessment=38, reduced_screening=28)
FINAL = Path('artifacts/alzheimers/final_model')
EVAL = Path('research/results/alzheimers/final_evaluation')
META = Path('datasets/metadata/alzheimers_preprocessing.json')
SPLIT = Path('datasets/metadata/alzheimers_split_indices.json')
BENCHMARK = Path('research/results/alzheimers/benchmarking/experiment_config.json')
TARGET = 'Diagnosis'
DISCLAIMER = ('Research and educational use only. Synthetic dataset classification, '
              'not a medical diagnosis or estimate of future Alzheimer disease risk. '
              'SHAP contributions describe model behaviour, not medical causation.')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked(root, item):
    root = Path(root).resolve()
    path = (root / item['path']).resolve()
    if not path.is_relative_to(root) or sha256(path) != item['sha256']:
        raise RuntimeError(f'Integrity check failed: {path}')
    return path


class FrozenAlzheimersModel:
    def __init__(self, configuration, root=ROOT):
        if configuration not in CONFIGS:
            raise ValueError(f'Unknown configuration: {configuration}')
        self.root = Path(root).resolve()
        self.configuration = configuration
        root = self.root
        bundle_path = root / FINAL / 'selection_bundle.json'
        bundle = read_json(bundle_path)
        complete = read_json(root / EVAL / 'evaluation_completed.json')
        if (bundle['status'] != 'frozen' or bundle['test_set_used_at_selection'] is not False
                or set(bundle['configurations']) != set(CONFIGS)
                or complete['status'] != 'completed'
                or complete['bundle_sha256'] != sha256(bundle_path)
                or complete['bootstrap_resamples'] != 2000):
            raise RuntimeError('Both frozen models and completed evaluation are required')
        self.bundle_sha256 = sha256(bundle_path)
        self.manifest_path = checked(root, bundle['configurations'][configuration])
        if self.manifest_path != root / FINAL / configuration / 'selection_manifest.json':
            raise RuntimeError('Unexpected manifest path')
        m = self.manifest = read_json(self.manifest_path)
        self.manifest_sha256 = sha256(self.manifest_path)
        self.metadata = read_json(root / META)
        pc = self.config = self.metadata['configurations'][configuration]
        cfg = read_json(root / BENCHMARK)
        self.raw_features = list(m['raw_feature_order'])
        self.feature_columns = list(m['feature_columns'])
        self.model_name = m['model']
        self.threshold = float(m['classification_threshold'])
        self.checkpoint_sha256 = m['checkpoint_sha256']
        if (m['configuration'] != configuration or m['disease'] != 'alzheimers'
                or m['selection_status'] != 'frozen' or m['test_set_used_at_selection'] is not False
                or m['model'] not in ('classical_dnn', 'hybrid') or self.threshold != .5
                or m['checkpoint'] != 'selected_model.pth'
                or self.raw_features != pc['raw_feature_order']
                or self.feature_columns != pc['classical_feature_order']
                or len(self.raw_features) != RAW_COUNTS[configuration]
                or len(set(self.raw_features)) != len(self.raw_features)
                or set(self.raw_features) & {TARGET, 'PatientID', 'DoctorInCharge'}
                or len(self.feature_columns) != ENCODED_COUNTS[configuration]
                or m['input_features'] != len(self.feature_columns)
                or m['preprocessor'] != pc['artefacts']['preprocessor']
                or m['preprocessor_sha256'] != m['preprocessor']['sha256']
                or m['preprocessing_metadata_sha256'] != sha256(root / META)
                or m['experiment_config_sha256'] != sha256(root / BENCHMARK)
                or m['source_hashes'] != cfg['source_hashes'] or m['versions'] != cfg['versions']
                or cfg['mode'] != 'full' or cfg['test_set_used'] is not False
                or m['split_sha256'] != self.metadata['split_sha256']
                or m['split_sha256'] != sha256(root / SPLIT)
                or self.metadata['preprocessing_fitted_on'] != 'train'
                or m['train_sha256'] != pc['datasets']['train']['classical']['sha256']
                or m['validation_sha256'] != pc['datasets']['validation']['classical']['sha256']):
            raise RuntimeError('Frozen model provenance mismatch')
        for source, digest in m['source_hashes'].items():
            checked(root, dict(path=source, sha256=digest))
        checked(root, dict(path='backend/ml/alzheimers/feature_cleaning.py',
                           sha256=self.metadata['cleaning_source_sha256']))
        for package, expected in {**self.metadata['versions'], **m['versions']}.items():
            if version(package) != expected:
                raise RuntimeError(f'Dependency mismatch: {package}; expected {expected}, found {version(package)}')
        # Check only aggregate evaluation metrics, not test features or individual predictions.
        metrics_path = (EVAL / configuration / 'test_metrics.json').as_posix()
        items = [i for i in complete['files'] if i['path'] == metrics_path]
        if len(items) != 1:
            raise RuntimeError('Missing completed evaluation metrics reference')
        metrics = read_json(checked(root, items[0]))
        if (metrics['checkpoint_sha256'] != self.checkpoint_sha256 or metrics['configuration'] != configuration
                or metrics['model'] != self.model_name or metrics['seed'] != m['seed']
                or metrics['threshold'] != self.threshold):
            raise RuntimeError('Evaluation/model mismatch')
        path = checked(root, m['preprocessor'])
        self.preprocessor = joblib.load(path)  # trusted local artefacts only
        if (list(self.preprocessor.feature_names_in_) != self.raw_features
                or list(self.preprocessor.get_feature_names_out()) != self.feature_columns):
            raise RuntimeError('Preprocessor feature order mismatch')
        # Reuse Phase 5.2 loader with strict checkpoint metadata/state checks.
        from backend.benchmarking.alzheimers.select_final_model import load_frozen_model
        self.model = load_frozen_model(root, m, self.manifest_path.parent / m['checkpoint'])
        self.model.eval()
        self._lock = RLock()

    def predict_processed(self, values):
        X = np.asarray(values, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != len(self.feature_columns) or not np.isfinite(X).all():
            raise ValueError('Invalid encoded feature matrix')
        if not len(X):
            return np.empty(0, dtype=float)
        with self._lock, torch.no_grad():
            p = np.concatenate([torch.sigmoid(self.model(batch)).cpu().numpy()
                                for batch in torch.from_numpy(X).split(32)]).astype(float)
        if p.shape != (len(X),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise RuntimeError('Invalid model probabilities')
        return p

    def predict_proba(self, values):
        """Return a 1-D positive-class probability array, not Nx2 probabilities."""
        if isinstance(values, pd.DataFrame):
            if values.columns.duplicated().any() or set(values.columns) != set(self.raw_features):
                raise ValueError('Raw feature columns mismatch')
            X = values.loc[:, self.raw_features].copy()
        else:
            values = np.asarray(values, dtype=float)
            if values.ndim != 2 or values.shape[1] != len(self.raw_features):
                raise ValueError('Invalid original feature matrix')
            X = pd.DataFrame(values, columns=self.raw_features)
        X = X.apply(pd.to_numeric, errors='raise')
        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError('Infinite original feature values')
        with self._lock:
            return self.predict_processed(self.preprocessor.transform(X))

    def load_original_partition(self, name):
        if name not in ('train', 'validation'):
            raise ValueError('SHAP cannot access test partitions')
        info = self.config['datasets'][name]
        original = pd.read_csv(checked(self.root, info['original']), float_precision='round_trip')
        encoded = pd.read_csv(checked(self.root, info['classical']), float_precision='round_trip')
        if (original.columns.tolist() != self.raw_features + [TARGET]
                or encoded.columns.tolist() != self.feature_columns + [TARGET]
                or len(original) != len(encoded) or len(original) != info['records']):
            raise RuntimeError('Original/encoded data schema mismatch')
        y = original[TARGET].to_numpy()
        if set(np.unique(y)) != {0, 1}:
            raise RuntimeError('Invalid partition labels')
        np.testing.assert_array_equal(y, encoded[TARGET].to_numpy())
        X = original[self.raw_features].apply(pd.to_numeric, errors='raise')
        np.testing.assert_allclose(self.preprocessor.transform(X), encoded[self.feature_columns].to_numpy(),
                                   rtol=1e-7, atol=1e-7)
        split = read_json(self.root / SPLIT)
        ids = np.asarray(split[f'{name}_indices'], dtype=int)
        if len(ids) != len(X) or len(np.unique(ids)) != len(ids):
            raise RuntimeError('Invalid reserved record indices')
        return X, y.astype(int), ids
