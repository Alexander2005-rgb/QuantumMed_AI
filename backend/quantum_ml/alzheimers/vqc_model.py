"""Alzheimer's four-qubit VQC; Qiskit V2 sampler, binary Hamming parity."""
from importlib.metadata import version
from pathlib import Path
import numpy as np
import joblib
if __package__:
    from .qsvm_model import FEATURES, validate_angles, build_feature_map
else:
    from qsvm_model import FEATURES, validate_angles, build_feature_map


def parity(bitstring):
    return int(bitstring).bit_count() % 2


def build_ansatz():
    try:
        from qiskit.circuit.library import real_amplitudes
    except ImportError:
        from qiskit.circuit.library import RealAmplitudes
        return RealAmplitudes(num_qubits=4, reps=2, entanglement='linear')
    return real_amplitudes(num_qubits=4, reps=2, entanglement='linear')


def versions():
    return {p: version(p) for p in ['qiskit','qiskit-machine-learning','numpy','scipy','scikit-learn','joblib']}


class AlzheimersVQC:
    def __init__(self, maxiter=100, shots=1024, seed=42):
        if maxiter < 13 or shots < 1:
            raise ValueError('COBYLA requires at least 13 evaluations for 12 parameters')
        self.maxiter, self.shots, self.seed = int(maxiter), int(shots), int(seed)
        self.feature_map = build_feature_map()
        self.ansatz = build_ansatz()
        if self.feature_map.num_parameters != 4 or self.ansatz.num_parameters != 12:
            raise RuntimeError('Unexpected circuit parameter count')
        self.initial_point = np.random.default_rng(self.seed).uniform(-.1,.1,12)
        self.history = []
        self.weights = None

    def callback(self, weights, loss):
        value = float(loss)
        if not np.isfinite(value):
            raise RuntimeError('Non-finite objective')
        self.history.append({'evaluation':len(self.history)+1,'loss':value})
        if len(self.history) == 1 or len(self.history)%10 == 0:
            print(f'COBYLA evaluation {len(self.history)} | loss={value:.6f}', flush=True)

    def build_model(self, training=False):
        from qiskit.primitives import StatevectorSampler
        from qiskit_machine_learning.algorithms import VQC
        try:
            from qiskit_machine_learning.optimizers import COBYLA
        except ImportError:
            from qiskit_algorithms.optimizers import COBYLA
        return VQC(feature_map=build_feature_map(), ansatz=build_ansatz(),
                   loss='cross_entropy', optimizer=COBYLA(maxiter=self.maxiter),
                   initial_point=self.initial_point.copy(),
                   sampler=StatevectorSampler(default_shots=self.shots,
                       seed=self.seed if training else self.seed+1),
                   interpret=parity, output_shape=2,
                   callback=self.callback if training else None)

    def fit(self, X, y):
        X = validate_angles(X)
        y = np.asarray(y)
        if y.shape != (len(X),) or set(np.unique(y)) != {0,1}:
            raise ValueError('Both aligned binary classes required')
        self.history = []
        model = self.build_model(training=True)
        model.fit(X, y.astype(int))
        self.weights = np.asarray(model.weights, dtype=float).copy()
        if self.weights.shape != (12,) or not np.isfinite(self.weights).all():
            raise RuntimeError('Invalid trained weights')
        result = model.fit_result
        self.optimizer_result = {'success':None if getattr(result,'success',None) is None else bool(result.success),
            'nfev':None if getattr(result,'nfev',None) is None else int(result.nfev),
            'message':str(getattr(result,'message','')),
            'final_objective':float(result.fun)}
        return self

    def predict_proba(self, X):
        X = validate_angles(X)
        if self.weights is None:
            raise RuntimeError('Model is not fitted')
        # Fresh seeded sampler for each call, including after checkpoint reload.
        qnn = self.build_model().neural_network
        p = np.asarray(qnn.forward(X, self.weights), dtype=float)
        if (p.shape != (len(X),2) or not np.isfinite(p).all()
            or np.any(p < -1e-10) or np.any(p > 1+1e-10)
            or not np.allclose(p.sum(axis=1),1,atol=1e-8,rtol=0)):
            raise RuntimeError('Invalid binary probability output')
        return np.clip(p,0,1)

    def predict(self, X, threshold=.5):
        return (self.predict_proba(X)[:,1] >= threshold).astype(int)

    def save(self, path, configuration, provenance):
        if self.weights is None:
            raise RuntimeError('Fit before saving')
        joblib.dump({'model_name':'vqc','configuration':configuration,
            'weights':self.weights,'initial_point':self.initial_point,'feature_columns':FEATURES,
            'num_qubits':4,'feature_reps':2,'ansatz_reps':2,'entanglement':'linear',
            'interpret':'hamming_parity','shots':self.shots,'maxiter':self.maxiter,
            'seed':self.seed,'inference_seed':self.seed+1,'threshold':.5,
            'versions':versions(),'provenance':provenance,'research_only':True},Path(path))

    @classmethod
    def load(cls,path):
        # Only load trusted local Joblib artefacts.
        d=joblib.load(path)
        expected={'model_name':'vqc','feature_columns':FEATURES,'num_qubits':4,
                  'feature_reps':2,'ansatz_reps':2,'entanglement':'linear',
                  'interpret':'hamming_parity','threshold':.5}
        if any(d[k]!=v for k,v in expected.items()) or d['inference_seed']!=d['seed']+1:
            raise ValueError('Unsupported VQC artefact')
        if d['versions']!=versions():
            raise RuntimeError('VQC dependency versions changed')
        obj=cls(d['maxiter'],d['shots'],d['seed'])
        obj.weights=np.asarray(d['weights'],dtype=float)
        obj.initial_point=np.asarray(d['initial_point'],dtype=float)
        if any(a.shape!=(12,) or not np.isfinite(a).all() for a in [obj.weights,obj.initial_point]):
            raise ValueError('Invalid parameter arrays')
        return obj


if __name__=='__main__':
    import tempfile
    X=np.random.default_rng(42).uniform(0,np.pi,(12,4))
    y=np.arange(12)%2
    model=AlzheimersVQC(maxiter=20,shots=128)
    print(model.feature_map.decompose().draw(output='text'))
    print(model.ansatz.decompose().draw(output='text'))
    model.fit(X,y)
    p=model.predict_proba(X)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'smoke.joblib'
        model.save(path,'smoke',{})
        np.testing.assert_allclose(AlzheimersVQC.load(path).predict_proba(X),p,atol=1e-8,rtol=0)
    print('VQC circuit, fit, probability and reload smoke test passed.')
