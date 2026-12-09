import React, { useState, useEffect } from 'react';
import { useLocation } from 'react-router-dom';
import api from '../api/client';
import { SAMPLE_MALIGNANT } from '../utils/sampleData';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
} from 'recharts';
import {
  Search,
  Atom,
  AlertTriangle,
  Info,
  RefreshCw,
  TrendingUp,
  TrendingDown,
  Layers,
  Sparkles,
} from 'lucide-react';
import { formatNumber } from '../utils/formatters';

export default function ExplainabilityStudio() {
  const location = useLocation();

  // If navigated from PredictStudio with feature state, use it; otherwise use default
  const initialFeatures = location.state?.features || SAMPLE_MALIGNANT;
  const initialModel = location.state?.modelSlug || 'classical-dnn';

  // State
  const [activeTab, setActiveTab] = useState('local'); // 'local' or 'global'
  const [selectedModel, setSelectedModel] = useState(initialModel);
  const [localExplanation, setLocalExplanation] = useState(null);
  const [globalExplanation, setGlobalExplanation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Compute local explanation
  const fetchLocalExplanation = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.post('/explanations', {
        diseaseSlug: 'breast-cancer-wdbc',
        modelSlug: selectedModel,
        features: initialFeatures,
        topN: 10,
      });

      if (res.data.success) {
        setLocalExplanation(res.data.data.explanation);
      }
    } catch (err) {
      console.error('Local SHAP error:', err);
      setError(err.response?.data?.error?.message || 'SHAP local attribution failed.');
    } finally {
      setLoading(false);
    }
  };

  // Fetch global feature ranking
  const fetchGlobalExplanation = async (modelSlug) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.get(`/explanations/global/${modelSlug}`);
      if (res.data.success) {
        setGlobalExplanation(res.data.data.explanation);
      }
    } catch (err) {
      console.error('Global SHAP error:', err);
      setError(err.response?.data?.error?.message || 'Global explanation retrieval failed.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (activeTab === 'local') {
      fetchLocalExplanation();
    } else {
      fetchGlobalExplanation('xgboost');
    }
  }, [activeTab]);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
              SHAP Explainability Studio
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-mono font-bold bg-cyan-950 text-cyan-400 border border-cyan-800">
              Shapley Additive Explanations
            </span>
          </div>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            Game-theoretic feature attribution quantifying individual and population-level morphometric impact.
          </p>
        </div>

        {/* Studio View Selector */}
        <div className="flex bg-slate-900 p-1 rounded-xl border border-slate-800">
          <button
            type="button"
            onClick={() => setActiveTab('local')}
            className={`px-4 py-1.5 rounded-lg text-xs font-mono font-semibold transition ${
              activeTab === 'local'
                ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            Local Instance SHAP
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('global')}
            className={`px-4 py-1.5 rounded-lg text-xs font-mono font-semibold transition ${
              activeTab === 'global'
                ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                : 'text-slate-400 hover:text-white'
            }`}
          >
            Global Feature Importance
          </button>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-800 text-xs text-rose-300 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* View 1: Local Instance SHAP */}
      {activeTab === 'local' && (
        <div className="space-y-6">
          {/* Summary Box */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="bg-slate-900/80 p-5 rounded-2xl border border-slate-800 space-y-1">
              <span className="text-xs font-mono text-slate-400">Model Analyzed</span>
              <div className="text-base font-bold text-white">
                {localExplanation?.modelName || 'Classical DNN Baseline'}
              </div>
            </div>
            <div className="bg-slate-900/80 p-5 rounded-2xl border border-slate-800 space-y-1">
              <span className="text-xs font-mono text-slate-400">Base Value (Expected E[f(x)])</span>
              <div className="text-base font-bold text-cyan-400">
                {localExplanation?.baseValue !== undefined ? formatNumber(localExplanation.baseValue, 4) : '0.3712'}
              </div>
            </div>
            <div className="bg-slate-900/80 p-5 rounded-2xl border border-slate-800 space-y-1">
              <span className="text-xs font-mono text-slate-400">Instance Prediction Score</span>
              <div className="text-base font-bold text-rose-400">
                {localExplanation?.predictionScore !== undefined ? formatNumber(localExplanation.predictionScore, 4) : '0.9420'}
              </div>
            </div>
          </div>

          {/* Waterfall Chart */}
          <div className="bg-slate-900/80 rounded-3xl p-6 sm:p-7 border border-slate-800 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800 pb-4">
              <div>
                <h3 className="text-base font-bold text-white">Top Contributing Features (SHAP Impact)</h3>
                <p className="text-xs text-slate-400">
                  Red pushes prediction towards Malignancy; Green decreases malignancy risk.
                </p>
              </div>
              <div className="flex items-center gap-4 text-xs font-mono">
                <span className="flex items-center gap-1.5 text-rose-400">
                  <span className="w-3 h-3 rounded bg-rose-500"></span> Increases Malignancy Risk
                </span>
                <span className="flex items-center gap-1.5 text-emerald-400">
                  <span className="w-3 h-3 rounded bg-emerald-500"></span> Decreases Risk
                </span>
              </div>
            </div>

            {loading ? (
              <div className="h-80 flex flex-col items-center justify-center gap-3">
                <RefreshCw className="w-8 h-8 text-cyan-500 animate-spin" />
                <span className="text-xs font-mono text-slate-400">Computing KernelExplainer marginals...</span>
              </div>
            ) : localExplanation?.chart?.data?.length > 0 ? (
              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    layout="vertical"
                    data={localExplanation.chart.data}
                    margin={{ top: 10, right: 30, left: 100, bottom: 5 }}
                  >
                    <XAxis type="number" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis
                      dataKey="displayName"
                      type="category"
                      stroke="#94a3b8"
                      tick={{ fontSize: 11 }}
                      width={120}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        borderRadius: '0.75rem',
                        fontSize: '12px',
                        color: '#f8fafc',
                      }}
                      formatter={(val, name, item) => [
                        `${formatNumber(item.payload.shapValue, 4)} (Impact: ${formatNumber(val, 4)})`,
                        'SHAP Attribution',
                      ]}
                    />
                    <ReferenceLine x={0} stroke="#475569" />
                    <Bar dataKey="barValue" radius={[0, 4, 4, 0]}>
                      {localExplanation.chart.data.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="text-center py-12 text-slate-400 font-mono text-xs">
                No explanation data available. Click below to compute.
              </div>
            )}
          </div>

          {/* Scientific Interpretation & Limitations */}
          <div className="bg-slate-900/50 p-6 rounded-2xl border border-slate-800 space-y-3">
            <div className="flex items-center gap-2 text-xs font-mono font-bold text-slate-300 uppercase">
              <Info className="w-4 h-4 text-cyan-400" />
              <span>Scientific Attribution Caveats</span>
            </div>
            <ul className="text-xs text-slate-400 space-y-1 list-disc list-inside">
              <li>SHAP explains model mathematical output dynamics, not biological etiology.</li>
              <li>Scores reflect reliance upon feature correlations within the WDBC training distribution.</li>
              <li>Strictly for research benchmarking; not certified for clinical treatment decision support.</li>
            </ul>
          </div>
        </div>
      )}

      {/* View 2: Global Feature Importance */}
      {activeTab === 'global' && (
        <div className="space-y-6">
          {/* Model Selector Bar */}
          <div className="flex items-center gap-2">
            <span className="text-xs font-mono text-slate-400">Model:</span>
            {['xgboost', 'random-forest', 'svm', 'logistic-regression'].map((slug) => (
              <button
                key={slug}
                type="button"
                onClick={() => fetchGlobalExplanation(slug)}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono uppercase transition ${
                  globalExplanation?.modelSlug === slug
                    ? 'bg-slate-800 text-cyan-400 border border-slate-700 font-bold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {slug}
              </button>
            ))}
          </div>

          {/* Global Bar Chart */}
          <div className="bg-slate-900/80 rounded-3xl p-6 sm:p-7 border border-slate-800 space-y-4">
            <div>
              <h3 className="text-base font-bold text-white">
                Global Mean Absolute SHAP Importance ({globalExplanation?.modelSlug})
              </h3>
              <p className="text-xs text-slate-400">
                Mean impact on model prediction magnitude across the validation cohort.
              </p>
            </div>

            {loading ? (
              <div className="h-80 flex items-center justify-center">
                <RefreshCw className="w-8 h-8 text-cyan-500 animate-spin" />
              </div>
            ) : globalExplanation?.chart?.data?.length > 0 ? (
              <div className="h-96 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    layout="vertical"
                    data={globalExplanation.chart.data}
                    margin={{ top: 10, right: 30, left: 110, bottom: 5 }}
                  >
                    <XAxis type="number" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis
                      dataKey="displayName"
                      type="category"
                      stroke="#94a3b8"
                      tick={{ fontSize: 11 }}
                      width={130}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#334155',
                        borderRadius: '0.75rem',
                        fontSize: '12px',
                        color: '#f8fafc',
                      }}
                      formatter={(val) => [formatNumber(val, 4), 'Mean |SHAP|']}
                    />
                    <Bar dataKey="meanAbsShap" fill="#06b6d4" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="text-center py-12 text-slate-400 font-mono text-xs">
                No global SHAP artifacts loaded.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
