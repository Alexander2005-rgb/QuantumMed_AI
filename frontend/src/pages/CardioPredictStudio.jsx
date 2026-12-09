import React, { useState, useEffect } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import api from '../api/client';
import ReportExtractionModal from '../components/ReportExtractionModal';
import {
  SAMPLE_CARDIO_HEALTHY,
  SAMPLE_CARDIO_HIGH_RISK,
  CARDIO_FEATURES_META,
} from '../utils/cardioData';
import {
  Heart,
  Activity,
  User,
  ShieldCheck,
  AlertTriangle,
  Clock,
  Sparkles,
  ArrowRight,
  RefreshCw,
  Search,
  CheckCircle,
  UploadCloud,
  FileText,
  Download,
} from 'lucide-react';
import { formatPct } from '../utils/formatters';
import { printClinicalReportPdf, downloadClinicalReportFile } from '../utils/reportDownload';

export default function CardioPredictStudio() {
  const navigate = useNavigate();
  const location = useLocation();

  // Features state
  const [features, setFeatures] = useState(() => ({
    ...SAMPLE_CARDIO_HEALTHY,
    ...(location.state?.extractedFeatures || {}),
  }));

  useEffect(() => {
    if (location.state?.extractedFeatures) {
      setFeatures((prev) => ({
        ...prev,
        ...location.state.extractedFeatures,
      }));
      setResult(null);
      setError(null);
    }
  }, [location.state?.extractedFeatures]);
  const [activeSection, setActiveSection] = useState('personal'); // 'personal', 'clinical', 'lifestyle'
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [isReportModalOpen, setIsReportModalOpen] = useState(false);

  const handleApplyReportFeatures = (extractedFeatures) => {
    setFeatures((prev) => ({
      ...prev,
      ...extractedFeatures,
    }));
    setResult(null);
    setError(null);
  };

  const handleInputChange = (key, value) => {
    setFeatures((prev) => ({
      ...prev,
      [key]: value === '' ? '' : Number(value),
    }));
  };

  const loadPreset = (preset) => {
    setFeatures({ ...preset });
    setResult(null);
    setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    // Validation
    if (features.ap_hi <= features.ap_lo) {
      setError('Systolic blood pressure (ap_hi) must be strictly greater than diastolic (ap_lo).');
      setLoading(false);
      return;
    }

    try {
      const res = await api.post('/cardiovascular/predict', features);
      setResult(res.data);
    } catch (err) {
      console.error('Cardio prediction error:', err);
      setError(
        err.response?.data?.detail ||
          err.response?.data?.message ||
          'Cardiovascular inference failed. Ensure Python ML service is running.'
      );
    } finally {
      setLoading(false);
    }
  };

  const personalFields = CARDIO_FEATURES_META.filter((f) => f.category === 'personal');
  const clinicalFields = CARDIO_FEATURES_META.filter((f) => f.category === 'clinical');
  const lifestyleFields = CARDIO_FEATURES_META.filter((f) => f.category === 'lifestyle');

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between border-b border-slate-800 pb-6">
        <div>
          <div className="flex items-center gap-3">
            <span className="p-2.5 rounded-xl bg-rose-500/10 text-rose-400 border border-rose-500/20">
              <Heart className="w-6 h-6 animate-pulse" />
            </span>
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
                Cardiovascular Prediction Studio
                <span className="px-2 py-0.5 text-xs font-semibold rounded-full bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
                  Hybrid QNN Deployed
                </span>
              </h1>
              <p className="text-sm text-slate-400">
                11-biomarker cardiovascular risk classification using PennyLane + PyTorch Hybrid Quantum Architecture
              </p>
            </div>
          </div>
        </div>

        {/* Presets & Report Upload */}
        <div className="mt-4 md:mt-0 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setIsReportModalOpen(true)}
            className="px-3.5 py-1.5 text-xs font-mono font-bold rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 shadow-md shadow-cyan-500/20 transition-all flex items-center gap-1.5"
          >
            <UploadCloud className="w-3.5 h-3.5 text-slate-950" />
            Upload Report (PDF / Image / Text)
          </button>
          <span className="text-xs text-slate-400 font-medium mr-1">Presets:</span>
          <button
            type="button"
            onClick={() => loadPreset(SAMPLE_CARDIO_HEALTHY)}
            className="px-3 py-1.5 text-xs font-medium rounded-lg bg-emerald-500/10 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-500/20 transition-all flex items-center gap-1.5"
          >
            <CheckCircle className="w-3.5 h-3.5" />
            Healthy Normal
          </button>
          <button
            type="button"
            onClick={() => loadPreset(SAMPLE_CARDIO_HIGH_RISK)}
            className="px-3 py-1.5 text-xs font-medium rounded-lg bg-rose-500/10 text-rose-300 border border-rose-500/30 hover:bg-rose-500/20 transition-all flex items-center gap-1.5"
          >
            <AlertTriangle className="w-3.5 h-3.5" />
            High Cardiovascular Risk
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Input Form Column (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          {/* Section Navigation Tabs */}
          <div className="flex border-b border-slate-800 space-x-4">
            <button
              onClick={() => setActiveSection('personal')}
              className={`pb-3 text-sm font-medium transition-colors border-b-2 flex items-center gap-2 ${
                activeSection === 'personal'
                  ? 'border-indigo-500 text-indigo-400'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <User className="w-4 h-4" />
              1. Personal Demographics ({personalFields.length})
            </button>
            <button
              onClick={() => setActiveSection('clinical')}
              className={`pb-3 text-sm font-medium transition-colors border-b-2 flex items-center gap-2 ${
                activeSection === 'clinical'
                  ? 'border-rose-500 text-rose-400'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <Activity className="w-4 h-4" />
              2. Clinical Examination ({clinicalFields.length})
            </button>
            <button
              onClick={() => setActiveSection('lifestyle')}
              className={`pb-3 text-sm font-medium transition-colors border-b-2 flex items-center gap-2 ${
                activeSection === 'lifestyle'
                  ? 'border-amber-500 text-amber-400'
                  : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
            >
              <ShieldCheck className="w-4 h-4" />
              3. Lifestyle Factors ({lifestyleFields.length})
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-6">
            <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-6 backdrop-blur-sm space-y-5">
              {/* Personal Section */}
              {activeSection === 'personal' && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {personalFields.map((field) => (
                    <div key={field.key} className="space-y-1.5">
                      <label className="text-xs font-semibold text-slate-300 flex justify-between">
                        <span>{field.label}</span>
                        {field.unit && <span className="text-slate-500 font-normal">({field.unit})</span>}
                      </label>
                      {field.type === 'select' ? (
                        <select
                          value={features[field.key]}
                          onChange={(e) => handleInputChange(field.key, e.target.value)}
                          className="w-full bg-slate-950 border border-slate-700/80 rounded-xl px-3.5 py-2.5 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        >
                          {field.options.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type="number"
                          step={field.step || 1}
                          min={field.min}
                          max={field.max}
                          value={features[field.key]}
                          onChange={(e) => handleInputChange(field.key, e.target.value)}
                          className="w-full bg-slate-950 border border-slate-700/80 rounded-xl px-3.5 py-2.5 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                        />
                      )}
                      <p className="text-[11px] text-slate-500">{field.desc}</p>
                    </div>
                  ))}
                </div>
              )}

              {/* Clinical Section */}
              {activeSection === 'clinical' && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {clinicalFields.map((field) => (
                    <div key={field.key} className="space-y-1.5">
                      <label className="text-xs font-semibold text-slate-300 flex justify-between">
                        <span>{field.label}</span>
                        {field.unit && <span className="text-slate-500 font-normal">({field.unit})</span>}
                      </label>
                      {field.type === 'select' ? (
                        <select
                          value={features[field.key]}
                          onChange={(e) => handleInputChange(field.key, e.target.value)}
                          className="w-full bg-slate-950 border border-slate-700/80 rounded-xl px-3.5 py-2.5 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-rose-500"
                        >
                          {field.options.map((opt) => (
                            <option key={opt.value} value={opt.value}>
                              {opt.label}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type="number"
                          step={field.step || 1}
                          min={field.min}
                          max={field.max}
                          value={features[field.key]}
                          onChange={(e) => handleInputChange(field.key, e.target.value)}
                          className="w-full bg-slate-950 border border-slate-700/80 rounded-xl px-3.5 py-2.5 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-rose-500"
                        />
                      )}
                      <p className="text-[11px] text-slate-500">{field.desc}</p>
                    </div>
                  ))}
                </div>
              )}

              {/* Lifestyle Section */}
              {activeSection === 'lifestyle' && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {lifestyleFields.map((field) => (
                    <div key={field.key} className="space-y-1.5">
                      <label className="text-xs font-semibold text-slate-300">
                        {field.label}
                      </label>
                      <select
                        value={features[field.key]}
                        onChange={(e) => handleInputChange(field.key, e.target.value)}
                        className="w-full bg-slate-950 border border-slate-700/80 rounded-xl px-3.5 py-2.5 text-sm text-slate-100 focus:outline-none focus:ring-2 focus:ring-amber-500"
                      >
                        {field.options.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {opt.label}
                          </option>
                        ))}
                      </select>
                      <p className="text-[11px] text-slate-500">{field.desc}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Error Banner */}
            {error && (
              <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-sm flex items-start gap-3">
                <AlertTriangle className="w-5 h-5 shrink-0 text-rose-400 mt-0.5" />
                <span>{error}</span>
              </div>
            )}

            {/* Submit Button */}
            <div className="flex items-center justify-between">
              <div className="text-xs text-slate-500">
                Classification threshold: <strong className="text-slate-300">0.500</strong> (Frozen Checkpoint)
              </div>
              <button
                type="submit"
                disabled={loading}
                className="px-6 py-3 rounded-xl bg-gradient-to-r from-rose-600 to-indigo-600 hover:from-rose-500 hover:to-indigo-500 text-white font-semibold text-sm shadow-lg shadow-rose-500/20 transition-all flex items-center gap-2 disabled:opacity-50"
              >
                {loading ? (
                  <>
                    <RefreshCw className="w-4 h-4 animate-spin" />
                    Executing Quantum Inference...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Run Cardiovascular Risk Prediction
                  </>
                )}
              </button>
            </div>
          </form>
        </div>

        {/* Results Column (5 cols) */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-6 backdrop-blur-sm space-y-6">
            <h2 className="text-base font-bold text-slate-200 flex items-center gap-2">
              <Activity className="w-5 h-5 text-indigo-400" />
              Inference Diagnostic Output
            </h2>

            {!result ? (
              <div className="text-center py-12 px-4 border border-dashed border-slate-800 rounded-xl space-y-3">
                <Heart className="w-10 h-10 text-slate-600 mx-auto" />
                <p className="text-sm font-medium text-slate-400">Ready for Patient Biomarkers</p>
                <p className="text-xs text-slate-500 max-w-xs mx-auto">
                  Adjust patient values or click a Preset, then trigger quantum inference to view real-time risk assessment.
                </p>
              </div>
            ) : (
              <div className="space-y-6">
                {/* Result Status Card */}
                <div
                  className={`p-5 rounded-xl border flex items-center justify-between ${
                    result.predicted_class === 1
                      ? 'bg-rose-500/10 border-rose-500/30 text-rose-300'
                      : 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                  }`}
                >
                  <div className="space-y-1">
                    <span className="text-xs font-semibold uppercase tracking-wider opacity-80">
                      Diagnostic Prediction
                    </span>
                    <h3 className="text-xl font-bold text-white">{result.predicted_label}</h3>
                    <div className="flex items-center gap-2 text-xs opacity-75">
                      <Clock className="w-3.5 h-3.5" />
                      Latency: {result.inference_time_ms} ms
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-3xl font-extrabold text-white">
                      {formatPct(result.probability)}
                    </div>
                    <span className="text-[11px] opacity-75">Positive Risk Score</span>
                  </div>
                </div>

                {/* Probability Bar */}
                <div className="space-y-2">
                  <div className="flex justify-between text-xs text-slate-400">
                    <span>Low Risk (0.0)</span>
                    <span className="font-semibold text-slate-200">
                      Threshold: {result.threshold}
                    </span>
                    <span>High Risk (1.0)</span>
                  </div>
                  <div className="h-3 w-full bg-slate-950 rounded-full overflow-hidden border border-slate-800 relative">
                    <div
                      className={`h-full transition-all duration-500 rounded-full ${
                        result.predicted_class === 1 ? 'bg-rose-500' : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, result.probability * 100))}%` }}
                    />
                    {/* Threshold marker */}
                    <div
                      className="absolute top-0 bottom-0 w-0.5 bg-amber-400 z-10"
                      style={{ left: `${result.threshold * 100}%` }}
                    />
                  </div>
                </div>

                {/* Model Architecture Metadata */}
                <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-2 text-xs">
                  <div className="flex justify-between text-slate-400">
                    <span>Model Architecture:</span>
                    <span className="text-slate-200 font-semibold">{result.model_name}</span>
                  </div>
                  <div className="flex justify-between text-slate-400">
                    <span>Quantum Framework:</span>
                    <span className="text-indigo-400 font-semibold">PennyLane + PyTorch</span>
                  </div>
                  <div className="flex justify-between text-slate-400">
                    <span>Execution Device:</span>
                    <span className="text-slate-200 uppercase">{result.device}</span>
                  </div>
                </div>

                {/* SHAP Action Button */}
                <button
                  type="button"
                  onClick={() =>
                    navigate('/cardiovascular/explainability', {
                      state: { features, predictionResult: result },
                    })
                  }
                  className="w-full py-3 px-4 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 font-medium text-xs flex items-center justify-center gap-2 transition-all"
                >
                  <Search className="w-4 h-4 text-indigo-400" />
                  Analyze SHAP Attribution for This Patient
                  <ArrowRight className="w-4 h-4" />
                </button>

                {/* Download / Print Clinical Report */}
                <div className="grid grid-cols-2 gap-2.5">
                  <button
                    type="button"
                    onClick={() =>
                      printClinicalReportPdf({
                        diseaseTitle: 'Cardiovascular Disease Prediction',
                        predictedLabel: result.predicted_label,
                        isPositive: result.predicted_class === 1,
                        probability: result.probability,
                        threshold: result.threshold,
                        modelName: result.model_name,
                        framework: 'PyTorch + PennyLane',
                        latencyMs: result.inference_time_ms,
                        features,
                      })
                    }
                    className="py-2.5 px-3 rounded-xl text-xs font-mono font-bold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition flex items-center justify-center gap-1.5"
                  >
                    <FileText className="w-3.5 h-3.5 text-rose-400" />
                    <span>Save PDF Report</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadClinicalReportFile(
                        {
                          diseaseTitle: 'Cardiovascular Disease Prediction',
                          predictedLabel: result.predicted_label,
                          isPositive: result.predicted_class === 1,
                          probability: result.probability,
                          threshold: result.threshold,
                          modelName: result.model_name,
                          framework: 'PyTorch + PennyLane',
                          latencyMs: result.inference_time_ms,
                          features,
                        },
                        'quantummed-cardiovascular-report'
                      )
                    }
                    className="py-2.5 px-3 rounded-xl text-xs font-mono font-bold bg-slate-800/70 hover:bg-slate-800 text-slate-300 border border-slate-700/70 transition flex items-center justify-center gap-1.5"
                  >
                    <Download className="w-3.5 h-3.5 text-cyan-400" />
                    <span>Download File</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      <ReportExtractionModal
        isOpen={isReportModalOpen}
        onClose={() => setIsReportModalOpen(false)}
        onApplyFeatures={handleApplyReportFeatures}
        disease="cardiovascular"
      />
    </div>
  );
}
