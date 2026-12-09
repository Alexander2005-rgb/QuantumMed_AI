import React, { useState, useEffect, useRef } from 'react';
import { useLocation, Link } from 'react-router-dom';
import api from '../api/client';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
  ReferenceLine,
} from 'recharts';
import {
  Brain,
  Sparkles,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
  TrendingDown,
  Layers,
  CheckCircle2,
  Database,
  ArrowLeft,
} from 'lucide-react';
import { formatPct } from '../utils/formatters';

const DEFAULT_SAMPLE_FULL = {
  Age: 76,
  Gender: 1,
  Ethnicity: 0,
  EducationLevel: 1,
  BMI: 27.2,
  Smoking: 0,
  AlcoholConsumption: 4.0,
  PhysicalActivity: 2.5,
  DietQuality: 5.0,
  SleepQuality: 6.2,
  FamilyHistoryAlzheimers: 1,
  CardiovascularDisease: 0,
  Diabetes: 0,
  Depression: 1,
  HeadInjury: 0,
  Hypertension: 1,
  SystolicBP: 142,
  DiastolicBP: 88,
  CholesterolTotal: 220,
  CholesterolLDL: 140,
  CholesterolHDL: 46,
  CholesterolTriglycerides: 175,
  MMSE: 18,
  FunctionalAssessment: 4.5,
  MemoryComplaints: 1,
  BehavioralProblems: 0,
  ADL: 5.0,
  Confusion: 1,
  Disorientation: 0,
  PersonalityChanges: 0,
  DifficultyCompletingTasks: 1,
  Forgetfulness: 1,
};

const REDUCED_FEATURE_KEYS = [
  'Age',
  'Gender',
  'Ethnicity',
  'EducationLevel',
  'BMI',
  'Smoking',
  'AlcoholConsumption',
  'PhysicalActivity',
  'DietQuality',
  'SleepQuality',
  'FamilyHistoryAlzheimers',
  'CardiovascularDisease',
  'Diabetes',
  'Depression',
  'HeadInjury',
  'Hypertension',
  'SystolicBP',
  'DiastolicBP',
  'CholesterolTotal',
  'CholesterolLDL',
  'CholesterolHDL',
  'CholesterolTriglycerides',
];

export default function AlzheimersExplainabilityStudio() {
  const location = useLocation();
  const initialConfig = location.state?.configuration || 'full_assessment';
  const initialFeatures = location.state?.features || DEFAULT_SAMPLE_FULL;

  const [configuration, setConfiguration] = useState(initialConfig);
  const [activeTab, setActiveTab] = useState('local'); // 'local' | 'global'
  const [enableCache, setEnableCache] = useState(false);

  const [localData, setLocalData] = useState(null);
  const [globalData, setGlobalData] = useState(null);
  const [localLoading, setLocalLoading] = useState(false);
  const [globalLoading, setGlobalLoading] = useState(false);
  const [error, setError] = useState(null);

  const inFlightLocalRef = useRef(false);

  const buildPayloadFeatures = (cfg) => {
    if (cfg === 'reduced_screening') {
      const subset = {};
      for (const k of REDUCED_FEATURE_KEYS) {
        subset[k] = initialFeatures[k] ?? DEFAULT_SAMPLE_FULL[k];
      }
      return subset;
    }
    return { ...DEFAULT_SAMPLE_FULL, ...initialFeatures };
  };

  const fetchGlobal = async (cfg) => {
    setGlobalLoading(true);
    setError(null);
    try {
      const res = await api.get('/alzheimers/explainability/global', {
        params: { configuration: cfg },
      });
      setGlobalData(res.data?.data || res.data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          err.response?.data?.message ||
          'Failed to load global SHAP importance.'
      );
    } finally {
      setGlobalLoading(false);
    }
  };

  const runLocalExplanation = async (cfg = configuration) => {
    if (inFlightLocalRef.current) return;
    inFlightLocalRef.current = true;
    setLocalLoading(true);
    setError(null);
    try {
      const res = await api.post('/alzheimers/explainability/local', {
        configuration: cfg,
        features: buildPayloadFeatures(cfg),
        enable_cache: enableCache,
      });
      setLocalData(res.data?.data || res.data);
    } catch (err) {
      if (err.response?.status === 429) {
        setError('Explainability service is temporarily busy (429). Please retry in a few seconds.');
      } else {
        setError(
          err.response?.data?.detail ||
            err.response?.data?.message ||
            'Failed to compute local SHAP explanation.'
        );
      }
    } finally {
      setLocalLoading(false);
      inFlightLocalRef.current = false;
    }
  };

  useEffect(() => {
    fetchGlobal(configuration);
    runLocalExplanation(configuration);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [configuration]);

  const waterfallChartData = (localData?.waterfall_coordinates || []).slice(0, 14).map((item) => ({
    name: item.display_name || item.feature,
    shap: Number(item.shap_value),
  }));

  const globalChartData = (globalData?.features || []).slice(0, 15).map((item) => ({
    name: item.display_name || item.feature,
    importance: Number(item.mean_abs_shap),
    pct: Number(item.importance_percentage),
  }));

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <Link
            to="/alzheimers/predict"
            className="inline-flex items-center gap-1.5 text-xs font-mono text-purple-400 hover:text-purple-300 mb-2"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Alzheimer&apos;s Prediction Studio
          </Link>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight flex items-center gap-2.5">
            <Brain className="w-7 h-7 text-purple-400" />
            Alzheimer&apos;s SHAP Explainability Studio
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Permutation SHAP attributions with strict additivity verification (tolerance &le; 0.0001).
          </p>
        </div>

        {/* Config Switcher */}
        <div className="flex items-center gap-2 bg-slate-900 p-1.5 rounded-xl border border-slate-800">
          {['full_assessment', 'reduced_screening'].map((cfg) => (
            <button
              key={cfg}
              type="button"
              onClick={() => setConfiguration(cfg)}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition ${
                configuration === cfg
                  ? 'bg-purple-600 text-white'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {cfg === 'full_assessment' ? 'Full Assessment (32)' : 'Reduced Screening (22)'}
            </button>
          ))}
        </div>
      </div>

      {/* Disclaimer */}
      <div className="p-4 rounded-2xl bg-amber-950/30 border border-amber-800/60 flex items-start gap-3">
        <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        <p className="text-xs text-amber-200/90 leading-relaxed">
          <strong className="text-amber-300">Research Interpretability Only:</strong> SHAP attributions explain model behaviour on benchmarked features and do not constitute clinical biomarkers or diagnostic evidence.
          {configuration === 'reduced_screening' &&
            ' Reduced screening excludes cognitive/symptom features and is not clinically validated.'}
        </p>
      </div>

      {/* Tabs & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setActiveTab('local')}
            className={`px-4 py-2 rounded-xl text-xs font-bold transition ${
              activeTab === 'local'
                ? 'bg-cyan-500 text-slate-950'
                : 'bg-slate-900 text-slate-300 border border-slate-800 hover:bg-slate-800'
            }`}
          >
            Local Instance Explanation
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('global')}
            className={`px-4 py-2 rounded-xl text-xs font-bold transition ${
              activeTab === 'global'
                ? 'bg-cyan-500 text-slate-950'
                : 'bg-slate-900 text-slate-300 border border-slate-800 hover:bg-slate-800'
            }`}
          >
            Global Feature Importance
          </button>
        </div>

        {activeTab === 'local' && (
          <div className="flex items-center gap-4">
            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={enableCache}
                onChange={(e) => setEnableCache(e.target.checked)}
                className="rounded border-slate-700 bg-slate-950 text-cyan-500"
              />
              <Database className="w-3.5 h-3.5 text-slate-400" />
              <span>Enable LRU Cache (300s TTL)</span>
            </label>
            <button
              type="button"
              disabled={localLoading}
              onClick={() => runLocalExplanation(configuration)}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-purple-600 hover:bg-purple-500 disabled:opacity-50 text-xs font-bold text-white transition"
            >
              {localLoading ? (
                <RefreshCw className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              Recompute SHAP
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="p-4 rounded-2xl bg-rose-950/50 border border-rose-800 text-xs text-rose-300 flex items-center justify-between">
          <span>{error}</span>
          <button
            type="button"
            onClick={() =>
              activeTab === 'local' ? runLocalExplanation(configuration) : fetchGlobal(configuration)
            }
            className="px-3 py-1 rounded-lg bg-rose-900/70 hover:bg-rose-800 text-white font-semibold"
          >
            Retry
          </button>
        </div>
      )}

      {/* LOCAL TAB */}
      {activeTab === 'local' && (
        <div className="space-y-6">
          {localLoading && !localData ? (
            <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-12 text-center animate-pulse space-y-3">
              <RefreshCw className="w-8 h-8 text-purple-400 animate-spin mx-auto" />
              <p className="text-sm text-slate-300 font-mono">
                Computing Permutation SHAP values across {configuration}...
              </p>
            </div>
          ) : localData ? (
            <>
              {/* Summary Strip */}
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
                <div className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800">
                  <div className="text-[11px] font-mono text-slate-400">Model Output</div>
                  <div className="text-lg font-bold text-white mt-1">
                    {formatPct(localData.positive_probability)}
                  </div>
                  <div className="text-[11px] text-slate-400">{localData.predicted_label}</div>
                </div>
                <div className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800">
                  <div className="text-[11px] font-mono text-slate-400">Baseline Prob</div>
                  <div className="text-lg font-bold text-slate-100 mt-1 font-mono">
                    {formatPct(localData.baseline_probability)}
                  </div>
                </div>
                <div className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800">
                  <div className="text-[11px] font-mono text-slate-400">Net SHAP Shift</div>
                  <div className="text-lg font-bold text-cyan-400 mt-1 font-mono">
                    {localData.total_shap_contribution >= 0 ? '+' : ''}
                    {Number(localData.total_shap_contribution).toFixed(4)}
                  </div>
                </div>
                <div className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800">
                  <div className="text-[11px] font-mono text-slate-400">Additivity Error</div>
                  <div className="text-lg font-bold text-emerald-400 mt-1 font-mono flex items-center gap-1">
                    <CheckCircle2 className="w-4 h-4" />
                    {Number(localData.additivity_error).toExponential(2)}
                  </div>
                </div>
                <div className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800">
                  <div className="text-[11px] font-mono text-slate-400">Cache / Latency</div>
                  <div className="text-sm font-bold text-slate-100 mt-1 font-mono">
                    {localData.cache_status} &bull; {Number(localData.processing_time_ms).toFixed(1)} ms
                  </div>
                  <div className="text-[11px] text-slate-500 truncate">{localData.model_architecture}</div>
                </div>
              </div>

              {/* Waterfall / Attribution Bar Chart */}
              <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-6">
                <h3 className="text-sm font-bold text-white mb-4 flex items-center gap-2">
                  <Layers className="w-4 h-4 text-cyan-400" />
                  Top Feature Attributions (SHAP Contribution to Positive Probability)
                </h3>
                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={waterfallChartData}
                      layout="vertical"
                      margin={{ top: 5, right: 30, left: 120, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis type="number" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis
                        dataKey="name"
                        type="category"
                        stroke="#cbd5e1"
                        width={110}
                        tick={{ fontSize: 11 }}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          borderRadius: '0.75rem',
                          fontSize: '12px',
                        }}
                      />
                      <ReferenceLine x={0} stroke="#475569" />
                      <Bar dataKey="shap" radius={[4, 4, 4, 4]}>
                        {waterfallChartData.map((entry, idx) => (
                          <Cell
                            key={`cell-${idx}`}
                            fill={entry.shap >= 0 ? '#f43f5e' : '#06b6d4'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Top 5 Positive & Negative Cards */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="rounded-2xl bg-slate-900/80 border border-rose-900/50 p-6 space-y-3">
                  <h4 className="text-sm font-bold text-rose-300 flex items-center gap-2">
                    <TrendingUp className="w-4 h-4" />
                    Top Positive Contributors (Increasing Probability)
                  </h4>
                  <div className="space-y-2">
                    {(localData.top_positive_contributors || []).slice(0, 5).map((item) => (
                      <div
                        key={item.feature}
                        className="flex items-center justify-between p-3 rounded-xl bg-rose-950/30 border border-rose-900/40 text-xs"
                      >
                        <div>
                          <div className="font-semibold text-white">{item.display_name}</div>
                          <div className="text-slate-400 font-mono">Value: {item.feature_value}</div>
                        </div>
                        <span className="font-mono font-bold text-rose-400">
                          +{Number(item.shap_value).toFixed(4)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-2xl bg-slate-900/80 border border-cyan-900/50 p-6 space-y-3">
                  <h4 className="text-sm font-bold text-cyan-300 flex items-center gap-2">
                    <TrendingDown className="w-4 h-4" />
                    Top Negative Contributors (Decreasing Probability)
                  </h4>
                  <div className="space-y-2">
                    {(localData.top_negative_contributors || []).slice(0, 5).map((item) => (
                      <div
                        key={item.feature}
                        className="flex items-center justify-between p-3 rounded-xl bg-cyan-950/30 border border-cyan-900/40 text-xs"
                      >
                        <div>
                          <div className="font-semibold text-white">{item.display_name}</div>
                          <div className="text-slate-400 font-mono">Value: {item.feature_value}</div>
                        </div>
                        <span className="font-mono font-bold text-cyan-400">
                          {Number(item.shap_value).toFixed(4)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </>
          ) : null}
        </div>
      )}

      {/* GLOBAL TAB */}
      {activeTab === 'global' && (
        <div className="space-y-6">
          {globalLoading ? (
            <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-12 text-center text-sm text-slate-400 font-mono">
              Loading global SHAP feature importance...
            </div>
          ) : globalData ? (
            <>
              <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-6">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <h3 className="text-sm font-bold text-white">
                    Global Mean |SHAP| Importance (Top 15 Features)
                  </h3>
                  <span className="text-[11px] font-mono text-slate-400">
                    {globalData.explanation_method} &bull; n={globalData.validation_sample_size} (Exploratory)
                  </span>
                </div>
                <div className="h-96 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={globalChartData}
                      layout="vertical"
                      margin={{ top: 5, right: 30, left: 130, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis type="number" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis
                        dataKey="name"
                        type="category"
                        stroke="#cbd5e1"
                        width={120}
                        tick={{ fontSize: 11 }}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          borderRadius: '0.75rem',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="importance" fill="#a855f7" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-2xl bg-slate-900/80 border border-slate-800 overflow-hidden">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950/80 text-slate-400 font-mono border-b border-slate-800">
                    <tr>
                      <th className="px-4 py-3">Rank</th>
                      <th className="px-4 py-3">Feature</th>
                      <th className="px-4 py-3 text-right">Mean |SHAP|</th>
                      <th className="px-4 py-3 text-right">Importance (%)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {(globalData.features || []).map((f, idx) => (
                      <tr key={f.feature} className="hover:bg-slate-800/40">
                        <td className="px-4 py-2.5 font-mono text-slate-500">#{idx + 1}</td>
                        <td className="px-4 py-2.5 font-semibold text-slate-200">
                          {f.display_name || f.feature}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono text-purple-300">
                          {Number(f.mean_abs_shap).toFixed(6)}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono text-slate-300">
                          {Number(f.importance_percentage).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : null}
        </div>
      )}
    </div>
  );
}
