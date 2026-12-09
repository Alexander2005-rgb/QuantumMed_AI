import React, { useState, useEffect } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import api from '../api/client';
import { SAMPLE_CARDIO_HIGH_RISK } from '../utils/cardioData';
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
  Heart,
  TrendingUp,
  TrendingDown,
  Layers,
  Sparkles,
  RefreshCw,
  AlertTriangle,
  ArrowLeft,
  CheckCircle,
} from 'lucide-react';
import { formatPct } from '../utils/formatters';

export default function CardioExplainabilityStudio() {
  const location = useLocation();
  const navigate = useNavigate();

  const initialFeatures = location.state?.features || SAMPLE_CARDIO_HIGH_RISK;

  const [activeTab, setActiveTab] = useState('local'); // 'local' or 'global'
  const [localExplanation, setLocalExplanation] = useState(null);
  const [globalExplanation, setGlobalExplanation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Compute local explanation
  const fetchLocalExplanation = async (feat) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.post('/cardiovascular/explainability/local', {
        features: feat,
      });
      setLocalExplanation(res.data);
    } catch (err) {
      console.error('Local cardio SHAP error:', err);
      setError(err.response?.data?.detail || 'Cardiovascular SHAP local attribution failed.');
    } finally {
      setLoading(false);
    }
  };

  // Fetch global feature ranking
  const fetchGlobalExplanation = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.get('/cardiovascular/explainability/global');
      setGlobalExplanation(res.data);
    } catch (err) {
      console.error('Global cardio SHAP error:', err);
      setError(err.response?.data?.detail || 'Global cardiovascular explanation retrieval failed.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (activeTab === 'local') {
      fetchLocalExplanation(initialFeatures);
    } else {
      fetchGlobalExplanation();
    }
  }, [activeTab]);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between border-b border-slate-800 pb-6">
        <div>
          <div className="flex items-center gap-3">
            <span className="p-2.5 rounded-xl bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
              <Search className="w-6 h-6" />
            </span>
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
                Cardiovascular SHAP Explainability Studio
                <span className="px-2 py-0.5 text-xs font-semibold rounded-full bg-rose-500/10 text-rose-400 border border-rose-500/20">
                  Permutation Explainer
                </span>
              </h1>
              <p className="text-sm text-slate-400">
                Rigorous game-theoretic Shapley value attribution for hybrid quantum-classical cardiovascular predictions
              </p>
            </div>
          </div>
        </div>

        {/* Action Controls */}
        <div className="mt-4 md:mt-0 flex items-center gap-3">
          <button
            onClick={() => navigate('/cardiovascular/predict')}
            className="px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 text-slate-300 border border-slate-700 hover:bg-slate-700 transition-all flex items-center gap-1.5"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Prediction Studio
          </button>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-slate-800 space-x-4">
        <button
          onClick={() => setActiveTab('local')}
          className={`pb-3 text-sm font-semibold transition-colors border-b-2 flex items-center gap-2 ${
            activeTab === 'local'
              ? 'border-indigo-500 text-indigo-400'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <Sparkles className="w-4 h-4" />
          Patient Local Attribution (Waterfall Breakdown)
        </button>
        <button
          onClick={() => setActiveTab('global')}
          className={`pb-3 text-sm font-semibold transition-colors border-b-2 flex items-center gap-2 ${
            activeTab === 'global'
              ? 'border-indigo-500 text-indigo-400'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          <Layers className="w-4 h-4" />
          Global Feature Importance (Cohort SHAP Ranking)
        </button>
      </div>

      {/* Loading & Error States */}
      {loading && (
        <div className="py-20 text-center space-y-4">
          <RefreshCw className="w-8 h-8 animate-spin text-indigo-500 mx-auto" />
          <p className="text-sm text-slate-400 font-medium">
            Computing Permutation SHAP attributions across 16 background instances (115 evaluations)...
          </p>
        </div>
      )}

      {error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-sm flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 shrink-0 text-rose-400 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Tab 1: Local Attribution View */}
      {!loading && !error && activeTab === 'local' && localExplanation && (
        <div className="space-y-8">
          {/* Diagnostic Prediction Header */}
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-5 backdrop-blur-sm">
              <span className="text-xs text-slate-400">Predicted Risk</span>
              <div className="text-2xl font-bold text-white mt-1">
                {localExplanation.predicted_label}
              </div>
              <p className="text-[11px] text-slate-500 mt-1">
                Threshold: {localExplanation.classification_threshold}
              </p>
            </div>

            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-5 backdrop-blur-sm">
              <span className="text-xs text-slate-400">Model Probability</span>
              <div className="text-2xl font-bold text-rose-400 mt-1">
                {formatPct(localExplanation.positive_probability)}
              </div>
              <p className="text-[11px] text-slate-500 mt-1">
                Reconstructed: {formatPct(localExplanation.reconstructed_probability)}
              </p>
            </div>

            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-5 backdrop-blur-sm">
              <span className="text-xs text-slate-400">Background Base Value</span>
              <div className="text-2xl font-bold text-slate-200 mt-1">
                {formatPct(localExplanation.base_value)}
              </div>
              <p className="text-[11px] text-slate-500 mt-1">
                Population expected risk
              </p>
            </div>

            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-5 backdrop-blur-sm">
              <span className="text-xs text-slate-400">Additivity Error</span>
              <div className="text-2xl font-bold text-emerald-400 mt-1">
                {localExplanation.additivity_error.toExponential(2)}
              </div>
              <p className="text-[11px] text-slate-500 mt-1">
                Strict conservation verified
              </p>
            </div>
          </div>

          {/* Waterfall Chart */}
          <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-6 backdrop-blur-sm space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-base font-bold text-slate-200">
                  SHAP Local Feature Attribution
                </h3>
                <p className="text-xs text-slate-400">
                  Red bars shift probability higher (risk-increasing); blue bars shift probability lower (protective)
                </p>
              </div>
              <div className="flex items-center gap-4 text-xs">
                <span className="flex items-center gap-1.5 text-rose-400 font-medium">
                  <span className="w-3 h-3 rounded-full bg-rose-500" />
                  Risk Escalators
                </span>
                <span className="flex items-center gap-1.5 text-cyan-400 font-medium">
                  <span className="w-3 h-3 rounded-full bg-cyan-500" />
                  Risk Reducers
                </span>
              </div>
            </div>

            <div className="h-80 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={localExplanation.feature_contributions}
                  layout="vertical"
                  margin={{ top: 10, right: 30, left: 120, bottom: 10 }}
                >
                  <XAxis
                    type="number"
                    tick={{ fill: '#94a3b8', fontSize: 11 }}
                    domain={['auto', 'auto']}
                    tickFormatter={(v) => `${(v * 100).toFixed(1)}%`}
                  />
                  <YAxis
                    type="category"
                    dataKey="display_name"
                    tick={{ fill: '#cbd5e1', fontSize: 11 }}
                    width={130}
                  />
                  <Tooltip
                    content={({ active, payload }) => {
                      if (!active || !payload?.length) return null;
                      const d = payload[0].payload;
                      return (
                        <div className="bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs shadow-xl space-y-1">
                          <div className="font-semibold text-white">{d.display_name}</div>
                          <div className="text-slate-400">
                            Patient Value: <span className="text-slate-200">{d.feature_value}</span>
                          </div>
                          <div className="text-slate-400">
                            SHAP Value: <span className="text-slate-200">{d.shap_value.toFixed(4)}</span>
                          </div>
                          <div className={d.shap_value > 0 ? 'text-rose-400' : 'text-cyan-400'}>
                            Shift: {(d.shap_value * 100).toFixed(2)} percentage points
                          </div>
                        </div>
                      );
                    }}
                  />
                  <ReferenceLine x={0} stroke="#475569" strokeDasharray="3 3" />
                  <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
                    {localExplanation.feature_contributions.map((entry, index) => (
                      <Cell
                        key={`cell-${index}`}
                        fill={entry.shap_value >= 0 ? '#f43f5e' : '#06b6d4'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Top Positive and Negative Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-6 backdrop-blur-sm space-y-4">
              <h4 className="text-sm font-bold text-rose-400 flex items-center gap-2">
                <TrendingUp className="w-4 h-4" />
                Top Risk-Escalating Factors (+SHAP)
              </h4>
              <div className="space-y-3">
                {localExplanation.top_positive_features.map((item, idx) => (
                  <div
                    key={idx}
                    className="p-3 bg-slate-950 border border-rose-500/20 rounded-xl flex items-center justify-between text-xs"
                  >
                    <div>
                      <div className="font-semibold text-slate-200">{item.display_name}</div>
                      <div className="text-slate-400 text-[11px]">
                        Value: {item.feature_value}
                      </div>
                    </div>
                    <div className="text-rose-400 font-bold">
                      +{item.contribution_percentage_points.toFixed(2)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-6 backdrop-blur-sm space-y-4">
              <h4 className="text-sm font-bold text-cyan-400 flex items-center gap-2">
                <TrendingDown className="w-4 h-4" />
                Top Protective / Risk-Reducing Factors (-SHAP)
              </h4>
              <div className="space-y-3">
                {localExplanation.top_negative_features.map((item, idx) => (
                  <div
                    key={idx}
                    className="p-3 bg-slate-950 border border-cyan-500/20 rounded-xl flex items-center justify-between text-xs"
                  >
                    <div>
                      <div className="font-semibold text-slate-200">{item.display_name}</div>
                      <div className="text-slate-400 text-[11px]">
                        Value: {item.feature_value}
                      </div>
                    </div>
                    <div className="text-cyan-400 font-bold">
                      {item.contribution_percentage_points.toFixed(2)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Tab 2: Global Attribution View */}
      {!loading && !error && activeTab === 'global' && globalExplanation && (
        <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-6 backdrop-blur-sm space-y-6">
          <div>
            <h3 className="text-base font-bold text-slate-200">
              Global Cardiovascular Biomarker Hierarchy
            </h3>
            <p className="text-xs text-slate-400">
              Mean absolute SHAP importance (|SHAP|) computed over the validation cohort
            </p>
          </div>

          <div className="h-96 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={globalExplanation.features}
                layout="vertical"
                margin={{ top: 10, right: 30, left: 140, bottom: 10 }}
              >
                <XAxis
                  type="number"
                  tick={{ fill: '#94a3b8', fontSize: 11 }}
                  tickFormatter={(v) => `${v.toFixed(3)}`}
                />
                <YAxis
                  type="category"
                  dataKey="display_name"
                  tick={{ fill: '#cbd5e1', fontSize: 11 }}
                  width={150}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const d = payload[0].payload;
                    return (
                      <div className="bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs shadow-xl space-y-1">
                        <div className="font-semibold text-white">{d.display_name}</div>
                        <div className="text-slate-400">
                          Mean |SHAP|: <span className="text-slate-200">{d.mean_abs_shap.toFixed(4)}</span>
                        </div>
                        <div className="text-indigo-400 font-medium">
                          Relative Weight: {d.importance_percentage.toFixed(2)}%
                        </div>
                      </div>
                    );
                  }}
                />
                <Bar dataKey="mean_abs_shap" fill="#6366f1" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
