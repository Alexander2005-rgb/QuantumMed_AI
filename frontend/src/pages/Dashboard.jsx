import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import api from '../api/client';
import MetricCard from '../components/MetricCard';
import UnifiedReportUploadModal from '../components/UnifiedReportUploadModal';
import {
  Activity,
  Cpu,
  Atom,
  Binary,
  Layers,
  ArrowRight,
  ShieldCheck,
  Sparkles,
  BarChart2,
  UploadCloud,
  Heart,
  Brain,
  Search,
} from 'lucide-react';
import { formatPct } from '../utils/formatters';

export default function Dashboard() {
  const [diseases, setDiseases] = useState([]);
  const [models, setModels] = useState([]);
  const [comparison, setComparison] = useState(null);
  const [loading, setLoading] = useState(true);
  const [uploadModalOpen, setUploadModalOpen] = useState(false);

  useEffect(() => {
    async function loadData() {
      try {
        const [diseasesRes, modelsRes, compareRes] = await Promise.all([
          api.get('/diseases'),
          api.get('/models'),
          api.get('/models/compare'),
        ]);

        // API returns array directly at data.data (not nested under .diseases / .models)
        if (diseasesRes.data.success) setDiseases(Array.isArray(diseasesRes.data.data) ? diseasesRes.data.data : diseasesRes.data.data?.diseases ?? []);
        if (modelsRes.data.success) setModels(Array.isArray(modelsRes.data.data) ? modelsRes.data.data : modelsRes.data.data?.models ?? []);
        if (compareRes.data.success) setComparison(compareRes.data.data);
      } catch (err) {
        console.error('Failed to load dashboard data:', err);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, []);

  const activeDisease = diseases.find((d) => d.status === 'active') || {
    name: 'Breast Cancer Diagnostic Classification',
    slug: 'breast-cancer-wdbc',
    datasetInfo: { name: 'Wisconsin Diagnostic Breast Cancer (WDBC)' },
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Hero Section */}
      <div className="relative rounded-3xl p-7 sm:p-10 bg-gradient-to-br from-slate-900/95 via-indigo-950/65 to-slate-900/95 border border-white/10 overflow-hidden shadow-2xl shadow-black/40">
        <div className="absolute inset-0 quantum-grid-bg opacity-50 pointer-events-none" />
        <div className="absolute -top-24 -right-24 w-96 h-96 bg-cyan-500/15 rounded-full blur-3xl animate-pulse-glow pointer-events-none" />
        <div className="absolute -bottom-24 -left-24 w-80 h-80 bg-purple-600/15 rounded-full blur-3xl pointer-events-none" />

        <div className="relative z-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-8 space-y-5">
            <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-cyan-950/80 border border-cyan-500/30 text-xs font-mono text-cyan-300 shadow-sm shadow-cyan-500/10">
              <Atom className="w-3.5 h-3.5 text-cyan-400 animate-spin-slow" />
              <span>Multi-Paradigm Quantum-Classical Intelligence</span>
            </div>
            <h1 className="text-3xl sm:text-4xl lg:text-[2.65rem] font-extrabold text-white tracking-tight leading-[1.15]">
              Hybrid Quantum-Classical ML for{' '}
              <span className="bg-gradient-to-r from-cyan-300 via-teal-200 to-purple-300 bg-clip-text text-transparent">
                Early Disease Detection
              </span>
            </h1>
            <p className="text-slate-300 text-sm sm:text-base leading-relaxed max-w-2xl">
              QuantumMed AI unites variational quantum circuits (Qiskit &amp; PennyLane) with deep and classical ensembles, delivering explainable multi-disease classification and rigorous empirical benchmarking.
            </p>
            <div className="pt-2 flex flex-wrap gap-3">
              <Link
                to="/predict"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-teal-400 hover:from-cyan-400 hover:to-teal-300 text-slate-950 font-bold text-sm shadow-lg shadow-cyan-500/25 transition-all hover:-translate-y-0.5"
              >
                <Cpu className="w-4 h-4" />
                Launch Prediction Studio
              </Link>
              <button
                type="button"
                onClick={() => setUploadModalOpen(true)}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white font-bold text-sm shadow-lg shadow-purple-500/25 transition-all hover:-translate-y-0.5"
              >
                <UploadCloud className="w-4 h-4" />
                Upload Report (All Models)
              </button>
              <Link
                to="/body-explorer"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-950/70 hover:bg-emerald-900/80 text-emerald-300 font-semibold text-sm border border-emerald-500/35 transition"
              >
                <Activity className="w-4 h-4" />
                Live Body Explorer
              </Link>
              <Link
                to="/benchmarking"
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] text-slate-200 font-semibold text-sm border border-white/10 transition"
              >
                <BarChart2 className="w-4 h-4 text-cyan-400" />
                Research Benchmarks
              </Link>
            </div>
          </div>

          {/* Right Hero Telemetry Panel */}
          <div className="lg:col-span-4 hidden lg:block">
            <div className="rounded-2xl bg-slate-950/80 backdrop-blur-xl border border-white/10 p-5 space-y-4 shadow-2xl relative overflow-hidden">
              <div className="absolute -right-8 -top-8 w-28 h-28 rounded-full border border-cyan-500/20 animate-spin-slow pointer-events-none" />
              <div className="absolute -right-4 -top-4 w-20 h-20 rounded-full border border-purple-500/20 animate-spin-slow pointer-events-none" />
              <div className="flex items-center justify-between border-b border-white/[0.07] pb-3 relative z-10">
                <span className="text-xs font-mono font-bold text-cyan-300 uppercase tracking-wider flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5" />
                  Platform Architecture
                </span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-800/80 flex items-center gap-1">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  3 ACTIVE
                </span>
              </div>
              <div className="space-y-2.5 text-xs font-mono relative z-10">
                <div className="flex items-center justify-between p-2.5 rounded-xl bg-white/[0.03] border border-white/[0.05]">
                  <span className="text-slate-400">Quantum Ansatz</span>
                  <span className="text-purple-300 font-semibold">4-Qubit Entangling</span>
                </div>
                <div className="flex items-center justify-between p-2.5 rounded-xl bg-white/[0.03] border border-white/[0.05]">
                  <span className="text-slate-400">Explainability</span>
                  <span className="text-cyan-300 font-semibold">Kernel &amp; Perm SHAP</span>
                </div>
                <div className="flex items-center justify-between p-2.5 rounded-xl bg-white/[0.03] border border-white/[0.05]">
                  <span className="text-slate-400">Validation Rigor</span>
                  <span className="text-emerald-300 font-semibold">5-Seed + Bootstrap CI</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <MetricCard
          title="Held-Out Test Accuracy"
          value={formatPct(comparison?.overallWinner?.metrics?.accuracy || 0.9767)}
          subtitle="Top model: Classical Deep Neural Network"
          badge="95% CI: 0.94 - 1.00"
          icon={ShieldCheck}
          color="emerald"
        />
        <MetricCard
          title="Test ROC-AUC Score"
          value="1.0000"
          subtitle="Held-out evaluation (86 samples)"
          badge="Sensitivity: 93.75%"
          icon={Activity}
          color="cyan"
        />
        <MetricCard
          title="Hybrid QNN Accuracy"
          value={formatPct(comparison?.summaryByParadigm?.hybrid?.topModel?.metrics?.accuracy || 0.9671)}
          subtitle="PennyLane 4-qubit parameterized ansatz"
          badge="5 seeds repeated"
          icon={Atom}
          color="purple"
        />
        <MetricCard
          title="Registered Models"
          value={models.length ? `${models.length} Models` : '9 Models'}
          subtitle="Classical, Hybrid, and Pure Quantum"
          badge="Frozen Checkpoints"
          icon={Binary}
          color="amber"
        />
      </div>

      {/* 3-Step Clinical-Quantum Workflow Strip */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <button
          type="button"
          onClick={() => setUploadModalOpen(true)}
          className="text-left p-4 rounded-2xl bg-slate-900/50 hover:bg-slate-900/80 border border-white/[0.07] hover:border-purple-500/35 transition group flex items-start gap-3.5"
        >
          <span className="w-7 h-7 rounded-lg bg-purple-500/15 border border-purple-500/30 text-purple-300 font-mono text-xs font-bold flex items-center justify-center shrink-0">
            01
          </span>
          <div>
            <div className="text-xs font-bold text-white group-hover:text-purple-200 transition">
              Ingest Report or Biomarkers
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5 leading-relaxed">
              Upload a PDF/lab report once or enter features directly in any disease studio.
            </p>
          </div>
        </button>

        <Link
          to="/predict"
          className="p-4 rounded-2xl bg-slate-900/50 hover:bg-slate-900/80 border border-white/[0.07] hover:border-cyan-500/35 transition group flex items-start gap-3.5"
        >
          <span className="w-7 h-7 rounded-lg bg-cyan-500/15 border border-cyan-500/30 text-cyan-300 font-mono text-xs font-bold flex items-center justify-center shrink-0">
            02
          </span>
          <div>
            <div className="text-xs font-bold text-white group-hover:text-cyan-200 transition">
              Hybrid Quantum-Classical Inference
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5 leading-relaxed">
              Evaluate across Classical DNN, PennyLane 4-Qubit QNN, and Qiskit QSVM/VQC.
            </p>
          </div>
        </Link>

        <Link
          to="/explainability"
          className="p-4 rounded-2xl bg-slate-900/50 hover:bg-slate-900/80 border border-white/[0.07] hover:border-emerald-500/35 transition group flex items-start gap-3.5"
        >
          <span className="w-7 h-7 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 font-mono text-xs font-bold flex items-center justify-center shrink-0">
            03
          </span>
          <div>
            <div className="text-xs font-bold text-white group-hover:text-emerald-200 transition">
              SHAP Attribution &amp; Audit
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5 leading-relaxed">
              Inspect per-feature SHAP waterfall attributions and save reproducible reports.
            </p>
          </div>
        </Link>
      </div>

      {/* Disease Registry & Modules */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Disease Modules Catalog</h2>
            <p className="text-xs text-slate-400 font-mono">Multi-disease extensible modular registry</p>
          </div>
          <span className="text-xs font-mono text-cyan-400 bg-cyan-950/60 border border-cyan-800/60 px-2.5 py-1 rounded-lg">
            Active: WDBC Nuclear Morphometry
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {/* Active: Breast Cancer */}
          <div className="p-6 rounded-2xl bg-gradient-to-br from-slate-900/90 to-indigo-950/35 backdrop-blur-xl border border-cyan-500/25 hover:border-cyan-400/50 transition-all duration-300 hover:-translate-y-0.5 shadow-xl shadow-black/30 relative overflow-hidden group flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-xl bg-cyan-500/10 border border-cyan-500/25 text-cyan-400">
                    <Cpu className="w-4 h-4" />
                  </div>
                  <span className="px-2.5 py-0.5 rounded-full text-[10px] font-mono font-bold bg-emerald-950/80 text-emerald-300 border border-emerald-700/60">
                    ACTIVE PIPELINE
                  </span>
                </div>
                <span className="text-xs font-mono text-slate-400">30 Features</span>
              </div>
              <h3 className="mt-4 text-lg font-bold text-white group-hover:text-cyan-200 transition">{activeDisease.name}</h3>
              <p className="mt-1.5 text-xs text-slate-300/90 leading-relaxed">
                Fine-needle aspirate nuclear morphometry for benign vs malignant breast lesion discrimination.
              </p>
            </div>
            <div className="mt-5 pt-4 border-t border-white/[0.07] flex items-center justify-between gap-2">
              <Link
                to="/explainability"
                className="text-[11px] font-mono text-slate-400 hover:text-cyan-300 inline-flex items-center gap-1 transition"
              >
                <Search className="w-3 h-3" /> SHAP
              </Link>
              <Link
                to="/predict"
                className="text-xs font-bold text-cyan-400 hover:text-cyan-300 inline-flex items-center gap-1 group-hover:translate-x-1 transition"
              >
                Inference Studio <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </div>
          </div>

          {/* Active: Cardiovascular Disease Module */}
          <div className="p-6 rounded-2xl bg-gradient-to-br from-slate-900/90 to-rose-950/35 backdrop-blur-xl border border-rose-500/25 hover:border-rose-400/50 transition-all duration-300 hover:-translate-y-0.5 shadow-xl shadow-black/30 relative overflow-hidden group flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-xl bg-rose-500/10 border border-rose-500/25 text-rose-400">
                    <Heart className="w-4 h-4" />
                  </div>
                  <span className="px-2.5 py-0.5 rounded-full text-[10px] font-mono font-bold bg-rose-950/80 text-rose-300 border border-rose-700/60">
                    HYBRID QNN
                  </span>
                </div>
                <span className="text-xs font-mono text-slate-400">11 Features</span>
              </div>
              <h3 className="mt-4 text-lg font-bold text-white group-hover:text-rose-200 transition">Cardiovascular Disease Prediction</h3>
              <p className="mt-1.5 text-xs text-slate-300/90 leading-relaxed">
                11 personal, clinical and lifestyle biomarkers evaluated across 10 models with PennyLane hybrid quantum neural network.
              </p>
            </div>
            <div className="mt-5 pt-4 border-t border-white/[0.07] flex items-center justify-between gap-2">
              <Link
                to="/cardiovascular/explainability"
                className="text-[11px] font-mono text-slate-400 hover:text-rose-300 inline-flex items-center gap-1 transition"
              >
                <Search className="w-3 h-3" /> SHAP
              </Link>
              <Link
                to="/cardiovascular/predict"
                className="text-xs font-bold text-rose-400 hover:text-rose-300 inline-flex items-center gap-1 group-hover:translate-x-1 transition"
              >
                Inference Studio <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </div>
          </div>

          {/* Active: Alzheimer's Disease Module */}
          <div className="p-6 rounded-2xl bg-gradient-to-br from-slate-900/90 to-purple-950/35 backdrop-blur-xl border border-purple-500/25 hover:border-purple-400/50 transition-all duration-300 hover:-translate-y-0.5 shadow-xl shadow-black/30 relative overflow-hidden group flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-xl bg-purple-500/10 border border-purple-500/25 text-purple-400">
                    <Brain className="w-4 h-4" />
                  </div>
                  <span className="px-2.5 py-0.5 rounded-full text-[10px] font-mono font-bold bg-purple-950/80 text-purple-300 border border-purple-700/60">
                    HYBRID QNN
                  </span>
                </div>
                <span className="text-xs font-mono text-slate-400">32 / 22 Features</span>
              </div>
              <h3 className="mt-4 text-lg font-bold text-white group-hover:text-purple-200 transition">Alzheimer&apos;s Disease Detection</h3>
              <p className="mt-1.5 text-xs text-slate-300/90 leading-relaxed">
                Dual-configuration benchmarked pipeline (Full Assessment &amp; Reduced Screening) with Permutation SHAP explainability.
              </p>
            </div>
            <div className="mt-5 pt-4 border-t border-white/[0.07] flex items-center justify-between gap-2">
              <Link
                to="/alzheimers/explainability"
                className="text-[11px] font-mono text-slate-400 hover:text-purple-300 inline-flex items-center gap-1 transition"
              >
                <Search className="w-3 h-3" /> SHAP
              </Link>
              <Link
                to="/alzheimers/predict"
                className="text-xs font-bold text-purple-400 hover:text-purple-300 inline-flex items-center gap-1 group-hover:translate-x-1 transition"
              >
                Inference Studio <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </div>
          </div>
        </div>
      </div>

      {/* Paradigm Architecture Exploration */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Model Architectures &amp; Paradigms</h2>
            <p className="text-xs text-slate-400 font-mono">Side-by-side empirical comparison across compute paradigms</p>
          </div>
          <Link
            to="/comparison"
            className="text-xs font-mono text-cyan-400 hover:text-cyan-300 inline-flex items-center gap-1 transition"
          >
            Full Comparison <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {/* Classical Paradigm */}
          <div className="p-6 rounded-2xl glass-card-hover border-blue-500/20 space-y-3.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-blue-400 font-mono text-xs font-bold uppercase">
                <Binary className="w-4 h-4" />
                <span>Classical ML &amp; Deep</span>
              </div>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-950/70 text-blue-300 border border-blue-800/60">
                30→16→8→4→1
              </span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">
              Logistic Regression, SVM, Random Forest, XGBoost, and a deep baseline neural network.
            </p>
            <div className="bg-slate-950/80 p-3.5 rounded-xl border border-white/[0.06] text-xs font-mono space-y-1.5">
              <div className="flex justify-between">
                <span className="text-slate-400">Classical DNN Test Acc:</span>
                <span className="text-white font-bold tabular-nums">97.67%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Inference Latency:</span>
                <span className="text-emerald-400">&lt; 40 ms</span>
              </div>
            </div>
          </div>

          {/* Hybrid Paradigm */}
          <div className="p-6 rounded-2xl glass-card-hover border-cyan-500/20 space-y-3.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-cyan-400 font-mono text-xs font-bold uppercase">
                <Layers className="w-4 h-4" />
                <span>Hybrid CQC</span>
              </div>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-950/70 text-cyan-300 border border-cyan-800/60">
                30→4Q→Readout
              </span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">
              Classical encoder compresses features to 4 qubits; PennyLane StronglyEntangling ansatz computes quantum states.
            </p>
            <div className="bg-slate-950/80 p-3.5 rounded-xl border border-white/[0.06] text-xs font-mono space-y-1.5">
              <div className="flex justify-between">
                <span className="text-slate-400">Mean 5-Seed Acc:</span>
                <span className="text-white font-bold tabular-nums">96.71%</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Quantum Circuit:</span>
                <span className="text-cyan-400">4 Qubits / Entangling</span>
              </div>
            </div>
          </div>

          {/* Quantum Paradigm */}
          <div className="p-6 rounded-2xl glass-card-hover border-purple-500/20 space-y-3.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-purple-400 font-mono text-xs font-bold uppercase">
                <Atom className="w-4 h-4" />
                <span>Pure Quantum (Qiskit)</span>
              </div>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-purple-950/70 text-purple-300 border border-purple-800/60">
                ZZFeatureMap
              </span>
            </div>
            <p className="text-xs text-slate-300 leading-relaxed">
              Quantum Support Vector Machine (QSVM) using quantum kernel state fidelities and Variational Quantum Classifier (VQC).
            </p>
            <div className="bg-slate-950/80 p-3.5 rounded-xl border border-white/[0.06] text-xs font-mono space-y-1.5">
              <div className="flex justify-between">
                <span className="text-slate-400">Quantum Kernel:</span>
                <span className="text-purple-300">ZZFeatureMap (4 Qubits)</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Simulator:</span>
                <span className="text-purple-400">Qiskit Aer Statevector</span>
              </div>
            </div>
          </div>
        </div>
      </div>
      <UnifiedReportUploadModal
        isOpen={uploadModalOpen}
        onClose={() => setUploadModalOpen(false)}
      />
    </div>
  );
}
