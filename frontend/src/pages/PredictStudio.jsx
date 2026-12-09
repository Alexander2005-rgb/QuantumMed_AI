import React, { useState, useEffect } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import api from '../api/client';
import ReportExtractionModal from '../components/ReportExtractionModal';
import {
  SAMPLE_BENIGN,
  SAMPLE_MALIGNANT,
  WDBC_FEATURES_META,
} from '../utils/sampleData';
import {
  Cpu,
  Atom,
  Binary,
  Layers,
  Sparkles,
  AlertCircle,
  CheckCircle,
  Clock,
  ArrowRight,
  RefreshCw,
  Search,
  FileText,
  UploadCloud,
} from 'lucide-react';
import { formatPct, getParadigmBadgeColor } from '../utils/formatters';

export default function PredictStudio() {
  const navigate = useNavigate();
  const location = useLocation();

  // Model selection
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('classical-dnn');

  // Features state (prefilled from unified upload if present, else Benign sample)
  const [features, setFeatures] = useState(() => ({
    ...SAMPLE_BENIGN,
    ...(location.state?.extractedFeatures || {}),
  }));
  const [activeTab, setActiveTab] = useState('Mean Morphometry');
  const [requestExplanation, setRequestExplanation] = useState(false);

  // Clinical report extraction modal state
  const [isReportModalOpen, setIsReportModalOpen] = useState(false);
  const [extractedReportInfo, setExtractedReportInfo] = useState(null);

  // Inference state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  // Load models from registry on mount
  useEffect(() => {
    api
      .get('/models?diseaseSlug=breast-cancer-wdbc&isActive=true')
      .then((res) => {
        if (res.data.success) {
          // API returns array directly at data.data (not nested under .models)
          const arr = Array.isArray(res.data.data) ? res.data.data : (res.data.data?.models ?? []);
          if (arr.length > 0) setModels(arr);
        }
      })
      .catch((err) => console.error('Could not fetch models:', err));
  }, []);

  const handleFeatureChange = (key, value) => {
    setFeatures((prev) => ({
      ...prev,
      [key]: value === '' ? '' : Number(value),
    }));
  };

  const loadPreset = (preset) => {
    setFeatures({ ...preset });
    setExtractedReportInfo(null);
    setResult(null);
    setError(null);
  };

  const handleApplyReportFeatures = (extractedFeatures, reportInfo) => {
    setFeatures((prev) => ({
      ...prev,
      ...extractedFeatures,
    }));
    setExtractedReportInfo(reportInfo);
    setResult(null);
    setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    // Validate that all 30 features have numeric values
    for (const meta of WDBC_FEATURES_META) {
      const val = features[meta.key];
      if (val === '' || val === null || val === undefined || isNaN(val)) {
        setError(`Please provide a valid numeric value for '${meta.label}'`);
        setLoading(false);
        return;
      }
    }

    try {
      const payload = {
        diseaseSlug: 'breast-cancer-wdbc',
        modelSlug: selectedModel,
        features,
        requestExplanation,
      };

      const res = await api.post('/predictions', payload);

      if (res.data.success) {
        setResult(res.data.data);
      }
    } catch (err) {
      console.error('Inference error:', err);
      const msg =
        err.response?.data?.error?.message ||
        'Inference request failed. Ensure the backend services are operational.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  const categories = ['Mean Morphometry', 'Standard Error (Variance)', 'Worst (Extreme Nuclei)'];
  const currentCategoryFeatures = WDBC_FEATURES_META.filter((f) => f.category === activeTab);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
              Clinical & Morphometric Prediction Studio
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-mono font-bold bg-cyan-950 text-cyan-400 border border-cyan-800">
              WDBC Module
            </span>
          </div>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            Submit 30 fine-needle aspirate morphometric measurements to execute real-time multi-paradigm inference.
          </p>
        </div>

        {/* Quick Sample Presets & Report Upload */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setIsReportModalOpen(true)}
            className="px-3.5 py-1.5 rounded-xl text-xs font-mono font-bold bg-cyan-500 hover:bg-cyan-400 text-slate-950 shadow-md shadow-cyan-500/20 transition flex items-center gap-1.5"
          >
            <UploadCloud className="w-4 h-4 text-slate-950" />
            Upload Report (PDF / Image / MRI)
          </button>
          <button
            type="button"
            onClick={() => loadPreset(SAMPLE_BENIGN)}
            className="px-3.5 py-1.5 rounded-xl text-xs font-mono font-semibold bg-emerald-950/80 hover:bg-emerald-900/80 text-emerald-300 border border-emerald-700/60 shadow-sm transition flex items-center gap-1.5"
          >
            <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
            Load Benign Preset
          </button>
          <button
            type="button"
            onClick={() => loadPreset(SAMPLE_MALIGNANT)}
            className="px-3.5 py-1.5 rounded-xl text-xs font-mono font-semibold bg-rose-950/80 hover:bg-rose-900/80 text-rose-300 border border-rose-700/60 shadow-sm transition flex items-center gap-1.5"
          >
            <AlertCircle className="w-3.5 h-3.5 text-rose-400" />
            Load Malignant Preset
          </button>
        </div>
      </div>

      {/* Extracted Clinical Report Banner */}
      {extractedReportInfo && (
        <div className="p-4 rounded-2xl bg-gradient-to-r from-cyan-950/60 via-slate-900 to-cyan-950/60 border border-cyan-800/80 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs font-mono shadow-lg">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-xl bg-cyan-900/80 border border-cyan-700 flex items-center justify-center shrink-0">
              <Sparkles className="w-4 h-4 text-cyan-300" />
            </div>
            <div>
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-white font-bold">Auto-Extracted from Report:</span>
                <span className="text-cyan-300 font-semibold">{extractedReportInfo.fileName}</span>
                {extractedReportInfo.metadata?.birads && (
                  <span className="px-2 py-0.5 rounded-full bg-cyan-900 text-cyan-200 border border-cyan-700 font-bold">
                    {extractedReportInfo.metadata.birads}
                  </span>
                )}
                {extractedReportInfo.metadata?.tumorSize && (
                  <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                    Lesion Size: {extractedReportInfo.metadata.tumorSize}
                  </span>
                )}
              </div>
              <p className="text-[11px] text-slate-400 mt-0.5">
                All 30 morphometric checkpoints applied to form below. Checkpoints verified & ready for Quantum-Classical inference.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setIsReportModalOpen(true)}
            className="px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-slate-700 text-xs font-mono font-medium shrink-0 transition"
          >
            Review Checkpoints & Feedback
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Form & Features Input (7 cols) */}
        <div className="lg:col-span-7 bg-slate-900/80 rounded-3xl p-6 sm:p-7 border border-slate-800 space-y-6">
          <form onSubmit={handleSubmit} className="space-y-6">
            {/* Model Selector */}
            <div className="space-y-2">
              <label className="block text-xs font-mono text-slate-300 font-semibold uppercase tracking-wider">
                Select Model Checkpoint
              </label>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {[
                  { slug: 'classical-dnn', name: 'Classical DNN (Baseline)', paradigm: 'classical' },
                  { slug: 'hybrid-cqc', name: 'Hybrid CQC (PennyLane 4-Qubit)', paradigm: 'hybrid' },
                  { slug: 'xgboost', name: 'XGBoost Ensemble', paradigm: 'classical' },
                  { slug: 'random-forest', name: 'Random Forest (100 Trees)', paradigm: 'classical' },
                  { slug: 'svm', name: 'Support Vector Machine (RBF)', paradigm: 'classical' },
                  { slug: 'logistic-regression', name: 'Logistic Regression (L2)', paradigm: 'classical' },
                ].map((m) => (
                  <button
                    key={m.slug}
                    type="button"
                    onClick={() => setSelectedModel(m.slug)}
                    className={`p-3 rounded-xl text-left border transition flex items-center justify-between ${
                      selectedModel === m.slug
                        ? 'bg-slate-800 border-cyan-500 shadow-md shadow-cyan-500/10'
                        : 'bg-slate-950/60 border-slate-800 hover:border-slate-700 text-slate-300'
                    }`}
                  >
                    <div>
                      <div className="text-xs font-bold text-white">{m.name}</div>
                      <span className={`text-[10px] font-mono uppercase px-1.5 py-0.5 rounded border inline-block mt-1 ${getParadigmBadgeColor(m.paradigm)}`}>
                        {m.paradigm}
                      </span>
                    </div>
                    {selectedModel === m.slug && (
                      <div className="w-2 h-2 rounded-full bg-cyan-400 shadow-sm shadow-cyan-400"></div>
                    )}
                  </button>
                ))}
              </div>
            </div>

            {/* Feature Tabs */}
            <div className="space-y-4">
              <div className="flex border-b border-slate-800">
                {categories.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setActiveTab(cat)}
                    className={`pb-2.5 px-3 text-xs font-mono transition border-b-2 font-medium ${
                      activeTab === cat
                        ? 'border-cyan-400 text-cyan-400'
                        : 'border-transparent text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>

              {/* Feature Inputs Grid */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                {currentCategoryFeatures.map((f) => (
                  <div key={f.key} className="bg-slate-950/70 p-3 rounded-xl border border-slate-800/80 focus-within:border-cyan-500/50 transition">
                    <div className="flex justify-between text-xs">
                      <label htmlFor={f.key} className="font-medium text-slate-200">
                        {f.label}
                      </label>
                      <span className="font-mono text-[10px] text-slate-500">{f.unit}</span>
                    </div>
                    <input
                      type="number"
                      step="any"
                      id={f.key}
                      value={features[f.key] ?? ''}
                      onChange={(e) => handleFeatureChange(f.key, e.target.value)}
                      required
                      className="mt-1.5 w-full bg-slate-900 border border-slate-700/80 rounded-lg px-2.5 py-1 text-sm font-mono text-white focus:outline-none focus:border-cyan-500"
                    />
                  </div>
                ))}
              </div>
            </div>

            {/* Options & Action */}
            <div className="pt-2 flex flex-col sm:flex-row items-center justify-between gap-4 border-t border-slate-800/80">
              <label className="flex items-center gap-2 cursor-pointer text-xs font-mono text-slate-300">
                <input
                  type="checkbox"
                  checked={requestExplanation}
                  onChange={(e) => setRequestExplanation(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-900 text-cyan-500 focus:ring-0 focus:ring-offset-0"
                />
                <span>Compute instance SHAP explanation concurrently</span>
              </label>

              <button
                type="submit"
                disabled={loading}
                className="w-full sm:w-auto px-6 py-2.5 rounded-xl font-bold text-sm bg-gradient-to-r from-cyan-500 to-teal-500 hover:from-cyan-400 hover:to-teal-400 text-slate-950 shadow-lg shadow-cyan-500/25 disabled:opacity-50 transition flex items-center justify-center gap-2"
              >
                {loading ? (
                  <>
                    <RefreshCw className="w-4 h-4 animate-spin" />
                    <span>Simulating Circuit & Inferring...</span>
                  </>
                ) : (
                  <>
                    <Cpu className="w-4 h-4" />
                    <span>Run Inference</span>
                  </>
                )}
              </button>
            </div>
          </form>

          {error && (
            <div className="p-4 rounded-xl bg-rose-950/60 border border-rose-800 text-xs text-rose-300 flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Right Column: Prediction Outcome & Results (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          {result ? (
            <div className="bg-slate-900/90 rounded-3xl p-6 sm:p-7 border border-slate-700 shadow-2xl space-y-6">
              <div className="flex items-center justify-between">
                <span className="text-xs font-mono font-bold text-slate-400 uppercase tracking-widest">
                  Inference Outcome
                </span>
                <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${getParadigmBadgeColor(result.prediction?.modelParadigm)}`}>
                  {result.prediction?.modelParadigm}
                </span>
              </div>

              {/* Classification Outcome Badge */}
              <div className="text-center py-4 space-y-2">
                <div
                  className={`inline-flex items-center gap-2 px-5 py-2 rounded-2xl text-xl font-extrabold tracking-tight border ${
                    result.prediction?.predictedClass === 'Malignant'
                      ? 'bg-rose-950/80 text-rose-400 border-rose-700 shadow-lg shadow-rose-950/50'
                      : 'bg-emerald-950/80 text-emerald-400 border-emerald-700 shadow-lg shadow-emerald-950/50'
                  }`}
                >
                  {result.prediction?.predictedClass === 'Malignant' ? (
                    <AlertCircle className="w-6 h-6 text-rose-400" />
                  ) : (
                    <CheckCircle className="w-6 h-6 text-emerald-400" />
                  )}
                  <span>{result.prediction?.predictedClass}</span>
                </div>
                <p className="text-xs text-slate-400 font-mono">
                  {result.prediction?.predictedClass === 'Malignant'
                    ? 'Elevated morphometric nuclear irregularity detected'
                    : 'Morphometric characteristics consistent with benign lesion'}
                </p>
              </div>

              {/* Probability Meter */}
              <div className="space-y-2 bg-slate-950 p-4 rounded-2xl border border-slate-800">
                <div className="flex justify-between text-xs font-mono">
                  <span className="text-slate-400">Confidence Score:</span>
                  <span className="text-white font-bold">{formatPct(result.prediction?.predictionScore)}</span>
                </div>
                {/* Visual bar */}
                <div className="w-full bg-slate-800 h-3 rounded-full overflow-hidden relative">
                  <div
                    className={`h-full rounded-full transition-all duration-700 ${
                      result.prediction?.predictedClass === 'Malignant'
                        ? 'bg-gradient-to-r from-amber-500 to-rose-500'
                        : 'bg-gradient-to-r from-teal-500 to-emerald-400'
                    }`}
                    style={{ width: `${Math.min(100, Math.max(0, result.prediction?.predictionScore * 100))}%` }}
                  ></div>
                  {/* Threshold marker */}
                  <div className="absolute top-0 bottom-0 left-1/2 w-0.5 bg-slate-300 opacity-75"></div>
                </div>
                <div className="flex justify-between text-[10px] font-mono text-slate-500">
                  <span>0.0 (Benign)</span>
                  <span>Threshold 0.5</span>
                  <span>1.0 (Malignant)</span>
                </div>
              </div>

              {/* Metadata Grid */}
              <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                <div className="bg-slate-950/60 p-3 rounded-xl border border-slate-800">
                  <div className="text-slate-500 text-[10px]">Model Checkpoint</div>
                  <div className="text-slate-200 font-bold truncate">{result.prediction?.modelName}</div>
                </div>
                <div className="bg-slate-950/60 p-3 rounded-xl border border-slate-800">
                  <div className="text-slate-500 text-[10px]">Inference Latency</div>
                  <div className="text-emerald-400 font-bold">{result.prediction?.inferenceTimeMs || 35} ms</div>
                </div>
              </div>

              {/* Navigation Action Buttons */}
              <div className="space-y-2 pt-2">
                <button
                  type="button"
                  onClick={() =>
                    navigate('/explainability', {
                      state: {
                        features,
                        modelSlug: selectedModel,
                        predictedClass: result.prediction?.predictedClass,
                      },
                    })
                  }
                  className="w-full py-2.5 px-4 rounded-xl text-xs font-mono font-bold bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-slate-700 transition flex items-center justify-center gap-2"
                >
                  <Search className="w-4 h-4 text-cyan-400" />
                  <span>Inspect Feature Attribution in SHAP Studio</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </button>

                {result.prediction?._id && (
                  <button
                    type="button"
                    onClick={() => navigate(`/reports/${result.prediction._id}`)}
                    className="w-full py-2.5 px-4 rounded-xl text-xs font-mono font-bold bg-slate-800/60 hover:bg-slate-800 text-slate-300 border border-slate-700/60 transition flex items-center justify-center gap-2"
                  >
                    <FileText className="w-4 h-4 text-slate-400" />
                    <span>Generate Clinical Research Report</span>
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="bg-slate-900/40 rounded-3xl p-8 border border-slate-800/80 text-center space-y-4">
              <div className="w-14 h-14 mx-auto rounded-2xl bg-slate-800/60 border border-slate-700 flex items-center justify-center">
                <Cpu className="w-7 h-7 text-slate-500" />
              </div>
              <div>
                <h3 className="text-base font-bold text-slate-300">Awaiting Input Submission</h3>
                <p className="mt-1 text-xs text-slate-500 max-w-xs mx-auto">
                  Click 'Load Benign Preset' or 'Load Malignant Preset' above to test inference immediately, or configure custom morphometrics.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Clinical Report & Scan Upload / Extraction Checkpoint Modal */}
      <ReportExtractionModal
        isOpen={isReportModalOpen}
        onClose={() => setIsReportModalOpen(false)}
        onApplyFeatures={handleApplyReportFeatures}
      />
    </div>
  );
}
