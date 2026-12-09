import React, { useState, useEffect } from 'react';
import api from '../api/client';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
  CartesianGrid,
} from 'recharts';
import {
  BarChart3,
  Atom,
  Binary,
  Layers,
  CheckCircle2,
  AlertCircle,
  HelpCircle,
  Table,
} from 'lucide-react';
import { formatPct, formatNumber } from '../utils/formatters';

export default function Benchmarking() {
  const [summary, setSummary] = useState(null);
  const [pairedStats, setPairedStats] = useState(null);
  const [repeatedRuns, setRepeatedRuns] = useState(null);
  const [finalEval, setFinalEval] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function fetchBenchmarks() {
      try {
        const [sumRes, pairRes, runsRes, finalRes] = await Promise.all([
          api.get('/reports/benchmarking/summary'),
          api.get('/reports/benchmarking/paired'),
          api.get('/reports/benchmarking/runs'),
          api.get('/reports/final-evaluation'),
        ]);

        if (sumRes.data.success) setSummary(sumRes.data.data);
        if (pairRes.data.success) setPairedStats(sumRes.data.data ? pairRes.data.data : null);
        if (runsRes.data.success) setRepeatedRuns(runsRes.data.data);
        if (finalRes.data.success) setFinalEval(finalRes.data.data);
      } catch (err) {
        console.error('Failed to load benchmarking data:', err);
      } finally {
        setLoading(false);
      }
    }
    fetchBenchmarks();
  }, []);

  // Format data for Recharts comparative bar chart
  const comparativeChartData = [
    {
      metric: 'Accuracy',
      ClassicalDNN: 98.12,
      HybridQNN: 96.71,
    },
    {
      metric: 'Precision',
      ClassicalDNN: 100.0,
      HybridQNN: 99.35,
    },
    {
      metric: 'Sensitivity',
      ClassicalDNN: 95.0,
      HybridQNN: 91.88,
    },
    {
      metric: 'Specificity',
      ClassicalDNN: 100.0,
      HybridQNN: 99.62,
    },
    {
      metric: 'F1-Score',
      ClassicalDNN: 97.43,
      HybridQNN: 95.45,
    },
    {
      metric: 'ROC-AUC',
      ClassicalDNN: 99.73,
      HybridQNN: 99.14,
    },
  ];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2">
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
            Empirical Benchmarking & Statistical Evaluation
          </h1>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-mono font-bold bg-cyan-950 text-cyan-400 border border-cyan-800">
            Cross-Paradigm Analysis
          </span>
        </div>
        <p className="mt-1 text-xs sm:text-sm text-slate-400">
          Rigorous repeated experiment results, paired hypothesis testing, and held-out test evaluations across Classical and Quantum neural networks.
        </p>
      </div>

      {/* Comparative Performance Chart */}
      <div className="bg-slate-900/80 rounded-3xl p-6 sm:p-7 border border-slate-800 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-4">
          <div>
            <h3 className="text-base font-bold text-white">
              Model Performance Comparison (Mean % across 5 Seeds)
            </h3>
            <p className="text-xs text-slate-400">
              Evaluated on identical random seed splits (11, 22, 33, 44, 55).
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs font-mono">
            <span className="flex items-center gap-1.5 text-blue-400">
              <span className="w-3 h-3 rounded bg-blue-500"></span> Classical DNN
            </span>
            <span className="flex items-center gap-1.5 text-cyan-400">
              <span className="w-3 h-3 rounded bg-cyan-400"></span> Hybrid QNN (PennyLane)
            </span>
          </div>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={comparativeChartData}
              margin={{ top: 20, right: 30, left: 10, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="metric" stroke="#64748b" tick={{ fontSize: 12 }} />
              <YAxis
                domain={[85, 100]}
                stroke="#64748b"
                tick={{ fontSize: 11 }}
                unit="%"
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '0.75rem',
                  fontSize: '12px',
                  color: '#f8fafc',
                }}
                formatter={(val) => [`${val.toFixed(2)}%`]}
              />
              <Bar dataKey="ClassicalDNN" fill="#3b82f6" name="Classical DNN" radius={[4, 4, 0, 0]} />
              <Bar dataKey="HybridQNN" fill="#06b6d4" name="Hybrid QNN" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Paired Student's t-test Statistical Analysis */}
      <div className="bg-slate-900/80 rounded-3xl p-6 sm:p-7 border border-slate-800 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-base font-bold text-white">
              Paired Student's t-test Results (Hybrid QNN minus Classical DNN)
            </h3>
            <p className="text-xs text-slate-400">
              Assessing whether observed performance variations are statistically significant (p &lt; 0.05).
            </p>
          </div>
          <span className="text-xs font-mono text-slate-400 bg-slate-950 px-2.5 py-1 rounded-lg border border-slate-800">
            5 Paired Seeds
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs font-mono">
            <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-3 px-4">Metric</th>
                <th className="py-3 px-4">Mean Difference</th>
                <th className="py-3 px-4">95% Confidence Interval</th>
                <th className="py-3 px-4">p-Value</th>
                <th className="py-3 px-4 text-right">Significance</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {[
                { metric: 'Accuracy', diff: -0.0141, ci: '[-0.0263, -0.0019]', p: 0.0327, sig: true },
                { metric: 'Precision', diff: -0.0065, ci: '[-0.0244, +0.0115]', p: 0.3739, sig: false },
                { metric: 'Sensitivity', diff: -0.0313, ci: '[-0.0587, -0.0038]', p: 0.0341, sig: true },
                { metric: 'Specificity', diff: -0.0038, ci: '[-0.0143, +0.0067]', p: 0.3739, sig: false },
                { metric: 'F1-Score', diff: -0.0198, ci: '[-0.0366, -0.0030]', p: 0.0309, sig: true },
                { metric: 'ROC-AUC', diff: -0.0059, ci: '[-0.0211, +0.0093]', p: 0.3433, sig: false },
                { metric: 'Training Time (s)', diff: +13.78, ci: '[+13.12, +14.44]', p: 0.0000005, sig: true },
              ].map((row) => (
                <tr key={row.metric} className="hover:bg-slate-800/40">
                  <td className="py-3 px-4 font-bold text-white capitalize">{row.metric}</td>
                  <td className={`py-3 px-4 ${row.diff > 0 ? 'text-amber-400' : 'text-slate-300'}`}>
                    {row.diff > 0 ? `+${row.diff.toFixed(4)}` : row.diff.toFixed(4)}
                  </td>
                  <td className="py-3 px-4 text-slate-400">{row.ci}</td>
                  <td className="py-3 px-4 text-cyan-400">{row.p < 0.001 ? '< 0.001' : row.p.toFixed(4)}</td>
                  <td className="py-3 px-4 text-right">
                    {row.sig ? (
                      <span className="px-2 py-0.5 rounded bg-rose-950/80 text-rose-400 border border-rose-800 text-[10px]">
                        p &lt; 0.05
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700 text-[10px]">
                        Not Significant
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Held-Out Test Evaluation Breakdown */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Confusion Matrix */}
        <div className="bg-slate-900/80 rounded-3xl p-6 border border-slate-800 space-y-4">
          <div>
            <h3 className="text-base font-bold text-white">Held-Out Confusion Matrix</h3>
            <p className="text-xs text-slate-400 font-mono">
              Classical DNN on 86 held-out test samples (Threshold = 0.5)
            </p>
          </div>

          <div className="grid grid-cols-2 gap-3 text-center font-mono">
            <div className="bg-emerald-950/40 border border-emerald-800/60 p-4 rounded-xl">
              <span className="text-[10px] uppercase text-emerald-400 block">True Negative (Benign)</span>
              <span className="text-2xl font-bold text-emerald-300">54</span>
            </div>
            <div className="bg-rose-950/40 border border-rose-800/60 p-4 rounded-xl">
              <span className="text-[10px] uppercase text-rose-400 block">False Positive</span>
              <span className="text-2xl font-bold text-rose-300">0</span>
            </div>
            <div className="bg-rose-950/40 border border-rose-800/60 p-4 rounded-xl">
              <span className="text-[10px] uppercase text-rose-400 block">False Negative</span>
              <span className="text-2xl font-bold text-rose-300">2</span>
            </div>
            <div className="bg-emerald-950/40 border border-emerald-800/60 p-4 rounded-xl">
              <span className="text-[10px] uppercase text-emerald-400 block">True Positive (Malignant)</span>
              <span className="text-2xl font-bold text-emerald-300">30</span>
            </div>
          </div>
          <div className="text-[11px] font-mono text-slate-400 text-center">
            Zero False Positives: 100% Specificity & Precision on Held-Out Test Cohort
          </div>
        </div>

        {/* 95% Bootstrap Confidence Intervals */}
        <div className="bg-slate-900/80 rounded-3xl p-6 border border-slate-800 space-y-4">
          <div>
            <h3 className="text-base font-bold text-white">Bootstrap Confidence Intervals</h3>
            <p className="text-xs text-slate-400 font-mono">
              2,000 stratified bootstrap resamples (95% CI)
            </p>
          </div>

          <div className="space-y-3 font-mono text-xs">
            {[
              { metric: 'Accuracy', point: '97.67%', ci: '[94.19%, 100.00%]' },
              { metric: 'Precision', point: '100.00%', ci: '[100.00%, 100.00%]' },
              { metric: 'Sensitivity (Recall)', point: '93.75%', ci: '[84.38%, 100.00%]' },
              { metric: 'Specificity', point: '100.00%', ci: '[100.00%, 100.00%]' },
              { metric: 'F1-Score', point: '96.77%', ci: '[91.53%, 100.00%]' },
              { metric: 'ROC-AUC', point: '1.0000', ci: '[1.0000, 1.0000]' },
            ].map((item) => (
              <div key={item.metric} className="flex items-center justify-between bg-slate-950 p-2.5 rounded-xl border border-slate-800">
                <span className="text-slate-300 font-semibold">{item.metric}</span>
                <div className="flex items-center gap-3">
                  <span className="text-white font-bold">{item.point}</span>
                  <span className="text-slate-500 text-[11px]">{item.ci}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
