"""Four-qubit Alzheimer's QSVM with an exact Qiskit fidelity kernel."""
from importlib.metadata import version
from pathlib import Path
import numpy as np
import joblib
from sklearn.svm import SVC

FEATURES = [f'q_feature_{i}' for i in range(4)]


def validate_angles(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 4 or not len(X):
        raise ValueError('Expected a nonempty (n, 4) array')
    if not np.isfinite(X).all() or np.any(X < -1e-10) or np.any(X > np.pi + 1e-10):
        raise ValueError('Quantum features must be finite angles in [0, pi]')
    return np.clip(X, 0, np.pi)


def build_feature_map():
    try:
        from qiskit.circuit.library import zz_feature_map
    except ImportError:
        from qiskit.circuit.library import ZZFeatureMap
        return ZZFeatureMap(feature_dimension=4, reps=2, entanglement='linear')
    return zz_feature_map(feature_dimension=4, reps=2, entanglement='linear')


class AlzheimersQSVM:
    def __init__(self, C=1.0, seed=42):
        from qiskit_machine_learning.kernels import FidelityStatevectorKernel
        self.C, self.seed = C, seed
        self.feature_map = build_feature_map()
        self.kernel = FidelityStatevectorKernel(feature_map=self.feature_map,
                                               shots=None, enforce_psd=True)
        self.classifier = SVC(kernel='precomputed', C=C, probability=True,
                              random_state=seed, cache_size=500)

    def compute_kernel(self, X, Y=None):
        X = validate_angles(X)
        Y = None if Y is None else validate_angles(Y)
        K = np.asarray(self.kernel.evaluate(x_vec=X, y_vec=Y), dtype=float)
        if K.shape != (len(X), len(X) if Y is None else len(Y)):
            raise RuntimeError('Unexpected kernel matrix dimensions')
        if not np.isfinite(K).all() or K.min() < -1e-8 or K.max() > 1 + 1e-8:
            raise RuntimeError('Invalid fidelity kernel')
        if Y is None:
            np.testing.assert_allclose(K, K.T, atol=1e-8, rtol=0)
            np.testing.assert_allclose(np.diag(K), 1, atol=1e-8, rtol=0)
            if np.linalg.eigvalsh(K).min() < -1e-7:
                raise RuntimeError('Training kernel is not PSD within tolerance')
        return K

    def fit(self, X, y):
        X = validate_angles(X)
        y = np.asarray(y)
        if y.shape != (len(X),) or set(np.unique(y)) != {0, 1}:
            raise ValueError('Expected aligned binary labels containing both classes')
        self.X_train = X.copy()
        self.train_kernel = self.compute_kernel(X)
        self.classifier.fit(self.train_kernel, y.astype(int))
        return self

    def prediction_kernel(self, X):
        return self.compute_kernel(X, self.X_train)

    def predict_proba(self, X):
        return self.classifier.predict_proba(self.prediction_kernel(X))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def save(self, path, configuration, provenance):
        joblib.dump({'model_name': 'qsvm', 'configuration': configuration,
                     'classifier': self.classifier, 'X_train': self.X_train,
                     'feature_columns': FEATURES, 'num_qubits': 4, 'reps': 2,
                     'entanglement': 'linear', 'kernel_type': 'fidelity_statevector',
                     'shots': None, 'C': self.C, 'seed': self.seed, 'threshold': 0.5,
                     'versions': {p: version(p) for p in ['qiskit','qiskit-machine-learning','scikit-learn','numpy']},
                     'provenance': provenance, 'research_only': True}, Path(path))

    @classmethod
    def load(cls, path):
        # Only load trusted local artefacts (Joblib uses pickle).
        obj = joblib.load(path)
        if (obj['model_name'] != 'qsvm' or obj['feature_columns'] != FEATURES
                or obj['num_qubits'] != 4 or obj['reps'] != 2
                or obj['entanglement'] != 'linear' or obj['shots'] is not None
                or obj['kernel_type'] != 'fidelity_statevector'):
            raise ValueError('Unsupported QSVM configuration')
        for package, expected in obj['versions'].items():
            if version(package) != expected:
                raise RuntimeError(f'Package version mismatch: {package}')
        model = cls(C=obj['C'], seed=obj['seed'])
        model.X_train = validate_angles(obj['X_train'])
        model.classifier = obj['classifier']
        if model.classifier.shape_fit_[0] != len(model.X_train):
            raise ValueError('Stored training size mismatch')
        return model


if __name__ == '__main__':
    rng = np.random.default_rng(42)
    X = rng.uniform(0, np.pi, (12, 4))
    y = np.tile([0, 1], 6)
    model = AlzheimersQSVM().fit(X, y)
    p = model.predict_proba(X[:3])
    assert p.shape == (3, 2) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-8)
    print(model.feature_map.draw(output='text'))
    print('Kernel, classifier and probability smoke test passed.')
