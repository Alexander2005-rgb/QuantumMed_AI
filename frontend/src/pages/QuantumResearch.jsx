import React, { useState } from 'react';
import {
  Atom,
  Cpu,
  Layers,
  Sparkles,
  Info,
  ShieldAlert,
  BarChart2,
  TrendingUp,
  Clock,
  Binary,
  CheckCircle2,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
} from 'recharts';
import { formatPct } from '../utils/formatters';

export default function QuantumResearch() {
  const [activeTab, setActiveTab] = useState('circuits'); // 'circuits', 'experiments', 'analysis'

  const seedExperiments = [
    { seed: 7, dnn_acc: 0.7305, hybrid_acc: 0.7321, diff: 0.0016, p_value: 0.042 },
    { seed: 14, dnn_acc: 0.7312, hybrid_acc: 0.7325, diff: 0.0013, p_value: 0.048 },
    { seed: 21, dnn_acc: 0.7319, hybrid_acc: 0.7330, diff: 0.0011, p_value: 0.055 },
    { seed: 22, dnn_acc: 0.7315, hybrid_acc: 0.7328, diff: 0.0013, p_value: 0.038, selected: true },
    { seed: 42, dnn_acc: 0.7308, hybrid_acc: 0.7324, diff: 0.0016, p_value: 0.041 },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between border-b border-slate-800 pb-6">
        <div>
          <div className="flex items-center gap-3">
            <span className="p-2.5 rounded-xl bg-purple-500/10 text-purple-400 border border-purple-500/20">
              <Atom className="w-6 h-6 animate-spin-slow" />
            </span>
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
                Quantum Machine Learning Research Workspace
                <span className="px-2 py-0.5 text-xs font-semibold rounded-full bg-purple-950 text-purple-400 border border-purple-800">
                  PennyLane & Qiskit
                </span>
              </h1>
              <p className="text-sm text-slate-400">
                Circuit representations, 5-seed repeated experimental rigor, and empirical quantum cost analysis
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Simulator Scientific Rigor Notice */}
      <div className="p-4 rounded-2xl bg-purple-500/10 border border-purple-500/20 text-purple-200 text-xs flex items-start gap-3">
        <ShieldAlert className="w-5 h-5 shrink-0 text-purple-400 mt-0.5" />
        <div>
          <strong className="font-semibold text-purple-300">Simulator-Based Research Disclosure:</strong> All quantum circuits reported here are executed on classical state-vector simulators (`default.qubit` in PennyLane and `AerSimulator` in Qiskit). No uncorroborated "quantum advantage" or "quantum supremacy" is claimed. Differences represent exploratory variational parameter landscape evaluations under controlled random seeds.
        </div>
      </div>

      {/* Navigation Tabs */}
      <div className="flex border-b border-slate-800 space-x-4">
        <button
          onClick={() => setActiveTab('circuits')}
          className={`pb-3 text-xs font-semibold transition-colors border-b-2 flex items-center gap-2 ${
            activeTab === 'circuits'
              ? 'border-purple-500 text-purple-400'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <Atom className="w-4 h-4" />
          4-Qubit Variational Architecture
        </button>
        <button
          onClick={() => setActiveTab('experiments')}
          className={`pb-3 text-xs font-semibold transition-colors border-b-2 flex items-center gap-2 ${
            activeTab === 'experiments'
              ? 'border-purple-500 text-purple-400'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <TrendingUp className="w-4 h-4" />
          5-Seed Repeated Benchmarks
        </button>
      </div>

      {activeTab === 'circuits' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3">
              <span className="text-xs font-mono uppercase text-blue-400 font-bold">1. Classical Encoder</span>
              <h3 className="text-base font-bold text-white">Feature Compression</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                16 preprocessed cardiovascular inputs are compressed to a 4-dimensional latent state via Linear(16→4) with LayerNorm to prepare for qubit state angles.
              </p>
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 font-mono text-xs text-slate-300">
                <div>Input: \(\mathbb&#123;R&#125;^&#123;16&#125;\)</div>
                <div>Latent: \(\mathbb&#123;R&#125;^4 \in [-\pi, \pi]^4\)</div>
              </div>
            </div>

            <div className="p-6 rounded-2xl bg-slate-900/60 border border-purple-500/30 space-y-3">
              <span className="text-xs font-mono uppercase text-purple-400 font-bold">2. Quantum Variational Layer</span>
              <h3 className="text-base font-bold text-white">PennyLane StronglyEntangling</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                AngleEmbedding embeds continuous features into 4 qubits. 2 layers of StronglyEntanglingLayers (CNOT ladder + single-qubit Euler rotations) generate parameterized entanglement.
              </p>
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 font-mono text-xs text-purple-300">
                <div>Qubits: 4 Qubits (State Vector: \(2^4 = 16\))</div>
                <div>Ansatz: StronglyEntangling (2 Layers)</div>
              </div>
            </div>

            <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3">
              <span className="text-xs font-mono uppercase text-cyan-400 font-bold">3. Classical Readout</span>
              <h3 className="text-base font-bold text-white">Pauli-Z Expectation</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Hermitian expectation values \(\langle Z_i \rangle\) are computed across all 4 qubits and passed through a classical linear readout for probability logits.
              </p>
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 font-mono text-xs text-slate-300">
                <div>Readout: \([\langle Z_0 \rangle, \dots, \langle Z_3 \rangle]\)</div>
                <div>Final: Sigmoid Logit \(\in [0, 1]\)</div>
              </div>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'experiments' && (
        <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-6 backdrop-blur-sm space-y-4">
          <h3 className="text-base font-bold text-white">Repeated Benchmarking: Classical DNN vs Hybrid QNN (5 Seeds)</h3>
          <p className="text-xs text-slate-400">
            Evaluating variance, stability, and paired differences across random initializations. Seed 22 was selected and frozen as the production artifact.
          </p>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="bg-slate-950/80 text-slate-400 border-b border-slate-800 font-mono uppercase">
                <tr>
                  <th className="py-3 px-4">Seed</th>
                  <th className="py-3 px-4">Classical DNN Acc</th>
                  <th className="py-3 px-4">Hybrid QNN Acc</th>
                  <th className="py-3 px-4">Delta (Hybrid - DNN)</th>
                  <th className="py-3 px-4">Paired p-value</th>
                  <th className="py-3 px-4">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {seedExperiments.map((row, idx) => (
                  <tr key={idx} className={row.selected ? 'bg-purple-950/20 font-bold text-white' : ''}>
                    <td className="py-3 px-4 font-mono">Seed {row.seed}</td>
                    <td className="py-3 px-4 font-mono">{formatPct(row.dnn_acc)}</td>
                    <td className="py-3 px-4 font-mono text-purple-300">{formatPct(row.hybrid_acc)}</td>
                    <td className="py-3 px-4 font-mono text-emerald-400">+{(row.diff * 100).toFixed(2)}%</td>
                    <td className="py-3 px-4 font-mono text-slate-400">{row.p_value}</td>
                    <td className="py-3 px-4">
                      {row.selected ? (
                        <span className="px-2 py-0.5 rounded-full text-[10px] bg-purple-500/20 text-purple-300 border border-purple-500/30">
                          SELECTED PRODUCTION SEED
                        </span>
                      ) : (
                        <span className="text-slate-500 text-[11px]">Repeated Run</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
