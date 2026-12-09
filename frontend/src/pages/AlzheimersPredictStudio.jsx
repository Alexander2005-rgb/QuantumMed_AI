import React, { useState, useEffect, useMemo } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import api from '../api/client';
import ReportExtractionModal from '../components/ReportExtractionModal';
import {
  Brain,
  Activity,
  User,
  HeartPulse,
  ShieldAlert,
  Clock,
  Sparkles,
  ArrowRight,
  RefreshCw,
  CheckCircle,
  AlertTriangle,
  Info,
  Sliders,
  UploadCloud,
  FileText,
  Download,
} from 'lucide-react';
import { formatPct } from '../utils/formatters';
import { printClinicalReportPdf, downloadClinicalReportFile } from '../utils/reportDownload';

const PRESET_HEALTHY_ADULT = {
  Age: 62,
  Gender: 0,
  Ethnicity: 0,
  EducationLevel: 2,
  BMI: 23.4,
  Smoking: 0,
  AlcoholConsumption: 2.5,
  PhysicalActivity: 6.5,
  DietQuality: 8.2,
  SleepQuality: 8.0,
  FamilyHistoryAlzheimers: 0,
  CardiovascularDisease: 0,
  Diabetes: 0,
  Depression: 0,
  HeadInjury: 0,
  Hypertension: 0,
  SystolicBP: 118,
  DiastolicBP: 76,
  CholesterolTotal: 185,
  CholesterolLDL: 105,
  CholesterolHDL: 62,
  CholesterolTriglycerides: 110,
  MMSE: 29,
  FunctionalAssessment: 9.2,
  MemoryComplaints: 0,
  BehavioralProblems: 0,
  ADL: 9.5,
  Confusion: 0,
  Disorientation: 0,
  PersonalityChanges: 0,
  DifficultyCompletingTasks: 0,
  Forgetfulness: 0,
};

const PRESET_HIGH_RISK = {
  Age: 81,
  Gender: 1,
  Ethnicity: 0,
  EducationLevel: 1,
  BMI: 29.8,
  Smoking: 1,
  AlcoholConsumption: 12.0,
  PhysicalActivity: 1.2,
  DietQuality: 3.1,
  SleepQuality: 4.8,
  FamilyHistoryAlzheimers: 1,
  CardiovascularDisease: 1,
  Diabetes: 1,
  Depression: 1,
  HeadInjury: 0,
  Hypertension: 1,
  SystolicBP: 158,
  DiastolicBP: 96,
  CholesterolTotal: 258,
  CholesterolLDL: 168,
  CholesterolHDL: 36,
  CholesterolTriglycerides: 265,
  MMSE: 14,
  FunctionalAssessment: 2.8,
  MemoryComplaints: 1,
  BehavioralProblems: 1,
  ADL: 3.2,
  Confusion: 1,
  Disorientation: 1,
  PersonalityChanges: 1,
  DifficultyCompletingTasks: 1,
  Forgetfulness: 1,
};

const GROUP_LABELS = {
  demographic: { label: 'Demographic', icon: User },
  lifestyle: { label: 'Lifestyle', icon: Activity },
  medical_history: { label: 'Medical History', icon: HeartPulse },
  blood_pressure: { label: 'Blood Pressure', icon: Activity },
  cholesterol: { label: 'Lipid Panel', icon: Sliders },
  cognitive: { label: 'Cognitive Assessment', icon: Brain },
  functional: { label: 'Functional Capacity', icon: CheckCircle },
  behavioural_symptoms: { label: 'Behavioural & Symptoms', icon: AlertTriangle },
};

const CATEGORY_OPTION_LABELS = {
  Gender: { 0: 'Male (0)', 1: 'Female (1)' },
  Ethnicity: { 0: 'Caucasian (0)', 1: 'African American (1)', 2: 'Asian (2)', 3: 'Other (3)' },
  EducationLevel: { 0: 'None (0)', 1: 'High School (1)', 2: "Bachelor's (2)", 3: 'Higher (3)' },
};

export default function AlzheimersPredictStudio() {
  const navigate = useNavigate();
  const location = useLocation();

  const [configuration, setConfiguration] = useState('full_assessment');
  const [schema, setSchema] = useState([]);
  const [configsMeta, setConfigsMeta] = useState([]);
  const [activeGroup, setActiveGroup] = useState('demographic');
  const [features, setFeatures] = useState(() => ({
    ...PRESET_HEALTHY_ADULT,
    ...(location.state?.extractedFeatures || {}),
  }));
  const [consentToStore, setConsentToStore] = useState(false);

  const [schemaLoading, setSchemaLoading] = useState(true);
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

  useEffect(() => {
    let cancelled = false;
    async function fetchSchema() {
      setSchemaLoading(true);
      setError(null);
      try {
        const [featRes, cfgRes] = await Promise.all([
          api.get('/alzheimers/features', { params: { configuration } }),
          api.get('/alzheimers/configurations'),
        ]);
        if (cancelled) return;
        const featPayload = featRes.data?.data || featRes.data;
        const cfgPayload = cfgRes.data?.data || cfgRes.data;
        const loadedSchema = featPayload?.features || [];
        setSchema(loadedSchema);
        setConfigsMeta(cfgPayload?.configurations || []);
        // Ensure activeGroup is valid for the current configuration
        const availableGroups = [...new Set(loadedSchema.map((f) => f.group))];
        if (availableGroups.length > 0 && !availableGroups.includes(activeGroup)) {
          setActiveGroup(availableGroups[0]);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err.response?.data?.detail ||
              err.response?.data?.message ||
              "Failed to load Alzheimer's feature schema."
          );
        }
      } finally {
        if (!cancelled) setSchemaLoading(false);
      }
    }
    fetchSchema();
    return () => {
      cancelled = true;
    };
  }, [configuration]);

  const groups = useMemo(() => {
    const seen = [];
    for (const f of schema) {
      if (!seen.includes(f.group)) seen.push(f.group);
    }
    return seen;
  }, [schema]);

  const activeConfigMeta = useMemo(
    () => configsMeta.find((c) => c.id === configuration),
    [configsMeta, configuration]
  );

  const currentFeaturesPayload = useMemo(() => {
    const payload = {};
    for (const f of schema) {
      const val = features[f.name];
      payload[f.name] = val === '' || val === undefined ? 0 : Number(val);
    }
    return payload;
  }, [schema, features]);

  const handleInputChange = (name, value) => {
    setFeatures((prev) => ({
      ...prev,
      [name]: value === '' ? '' : Number(value),
    }));
  };

  const applyPreset = (preset) => {
    setFeatures({ ...preset });
    setResult(null);
    setError(null);
  };

  const handleConfigChange = (nextConfig) => {
    if (nextConfig === configuration) return;
    setConfiguration(nextConfig);
    setResult(null);
    setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await api.post('/alzheimers/predict', {
        configuration,
        features: currentFeaturesPayload,
        consent_to_store: consentToStore,
      });
      setResult(res.data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          err.response?.data?.message ||
          err.response?.data?.error?.message ||
          "Alzheimer's inference failed. Ensure the Python ML service is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const activeFields = schema.filter((f) => f.group === activeGroup);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-purple-950/70 border border-purple-800/70 text-xs font-mono text-purple-300 mb-2">
            <Brain className="w-3.5 h-3.5" />
            <span>Alzheimer&apos;s Disease Research Module</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
            Alzheimer&apos;s Inference Studio
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Evaluate frozen benchmarked models across full clinical assessment (32 features) or reduced screening (22 features).
          </p>
        </div>

        {/* Presets & Report Upload */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setIsReportModalOpen(true)}
            className="px-3.5 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-xs font-mono font-bold text-slate-950 shadow-md shadow-cyan-500/20 transition inline-flex items-center gap-1.5"
          >
            <UploadCloud className="w-3.5 h-3.5 text-slate-950" />
            Upload Report (PDF / Image / Text)
          </button>
          <button
            type="button"
            onClick={() => applyPreset(PRESET_HEALTHY_ADULT)}
            className="px-3.5 py-2 rounded-xl bg-emerald-950/60 hover:bg-emerald-900/60 border border-emerald-800/80 text-xs font-semibold text-emerald-300 transition"
          >
            Healthy Adult Preset
          </button>
          <button
            type="button"
            onClick={() => applyPreset(PRESET_HIGH_RISK)}
            className="px-3.5 py-2 rounded-xl bg-rose-950/60 hover:bg-rose-900/60 border border-rose-800/80 text-xs font-semibold text-rose-300 transition"
          >
            High Risk Profile Preset
          </button>
        </div>
      </div>

      {/* Research Disclaimer */}
      <div className="p-4 rounded-2xl bg-amber-950/30 border border-amber-800/60 flex items-start gap-3">
        <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        <div className="text-xs text-amber-200/90 leading-relaxed">
          <strong className="text-amber-300">Academic Research Prototype Only:</strong> Outputs represent statistical probabilities from frozen research checkpoints on synthetic/benchmark tabular cohorts. They are <strong>not</strong> clinical diagnoses and must not guide medical decisions.
        </div>
      </div>

      {/* Configuration Selector */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <button
          type="button"
          onClick={() => handleConfigChange('full_assessment')}
          className={`p-5 rounded-2xl border text-left transition ${
            configuration === 'full_assessment'
              ? 'bg-purple-950/40 border-purple-500/80 shadow-lg shadow-purple-500/10'
              : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="text-sm font-bold text-white">Full Assessment</span>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-purple-950 text-purple-300 border border-purple-800">
              32 Raw &rarr; 38 Encoded
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1.5">
            Includes MMSE, Functional Assessment, ADL, and behavioural symptoms. Selected model:{' '}
            <span className="text-slate-200 font-mono">
              {configsMeta.find((c) => c.id === 'full_assessment')?.model_architecture || 'Hybrid QNN'}
            </span>
          </p>
        </button>

        <button
          type="button"
          onClick={() => handleConfigChange('reduced_screening')}
          className={`p-5 rounded-2xl border text-left transition ${
            configuration === 'reduced_screening'
              ? 'bg-cyan-950/40 border-cyan-500/80 shadow-lg shadow-cyan-500/10'
              : 'bg-slate-900/70 border-slate-800 hover:border-slate-700'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="text-sm font-bold text-white">Reduced Screening</span>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-cyan-950 text-cyan-300 border border-cyan-800">
              22 Raw &rarr; 28 Encoded
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1.5">
            Excludes cognitive, functional, and symptom features. Selected model:{' '}
            <span className="text-slate-200 font-mono">
              {configsMeta.find((c) => c.id === 'reduced_screening')?.model_architecture || 'Classical DNN'}
            </span>
          </p>
        </button>
      </div>

      {/* Reduced Screening Warning */}
      {configuration === 'reduced_screening' && (
        <div className="p-4 rounded-2xl bg-rose-950/30 border border-rose-800/70 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="text-xs text-rose-200 leading-relaxed">
            <strong className="text-rose-300">Non-Clinical Screening Limitation:</strong>{' '}
            {activeConfigMeta?.clinical_note ||
              "Reduced screening excludes cognitive, functional, and symptom features and is NOT a clinically validated predictor of future Alzheimer's onset (empirical ROC-AUC ~0.48 on held-out test data)."}
          </div>
        </div>
      )}

      {/* Main Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {/* Form Column */}
        <form onSubmit={handleSubmit} className="lg:col-span-2 space-y-6">
          <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-6 space-y-6">
            {/* Section Tabs */}
            <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-4">
              {groups.map((grp) => {
                const meta = GROUP_LABELS[grp] || { label: grp, icon: Info };
                const Icon = meta.icon;
                const count = schema.filter((f) => f.group === grp).length;
                return (
                  <button
                    key={grp}
                    type="button"
                    onClick={() => setActiveGroup(grp)}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold transition ${
                      activeGroup === grp
                        ? 'bg-purple-600 text-white shadow'
                        : 'bg-slate-800/80 text-slate-300 hover:bg-slate-800'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span>{meta.label}</span>
                    <span className="text-[10px] opacity-75 font-mono">({count})</span>
                  </button>
                );
              })}
            </div>

            {/* Fields */}
            {schemaLoading ? (
              <div className="py-12 text-center text-sm text-slate-400 font-mono">
                Loading {configuration} feature schema...
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                {activeFields.map((field) => {
                  const val = features[field.name] ?? '';
                  const isBinary = field.type === 'binary';
                  const isCategorical = field.type === 'categorical';
                  const allowed = field.constraints?.allowed_values || [];

                  return (
                    <div key={field.name} className="space-y-1.5">
                      <label className="flex items-center justify-between text-xs font-semibold text-slate-300">
                        <span>{field.display_name}</span>
                        {field.unit && (
                          <span className="text-[11px] font-mono text-slate-500">{field.unit}</span>
                        )}
                      </label>

                      {isBinary ? (
                        <select
                          value={val}
                          onChange={(e) => handleInputChange(field.name, e.target.value)}
                          className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-100 focus:outline-none focus:border-purple-500"
                        >
                          <option value={0}>
                            {CATEGORY_OPTION_LABELS[field.name]?.[0] || 'No / Absent (0)'}
                          </option>
                          <option value={1}>
                            {CATEGORY_OPTION_LABELS[field.name]?.[1] || 'Yes / Present (1)'}
                          </option>
                        </select>
                      ) : isCategorical ? (
                        <select
                          value={val}
                          onChange={(e) => handleInputChange(field.name, e.target.value)}
                          className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-100 focus:outline-none focus:border-purple-500"
                        >
                          {allowed.map((code) => (
                            <option key={code} value={code}>
                              {CATEGORY_OPTION_LABELS[field.name]?.[code] || `Code ${code}`}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <input
                          type="number"
                          step="any"
                          min={field.constraints?.min}
                          max={field.constraints?.max}
                          value={val}
                          onChange={(e) => handleInputChange(field.name, e.target.value)}
                          className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-100 font-mono focus:outline-none focus:border-purple-500"
                        />
                      )}

                      {field.constraints?.min !== undefined && (
                        <p className="text-[10px] font-mono text-slate-500">
                          Valid range: {field.constraints.min} &ndash; {field.constraints.max}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {/* Consent & Submit */}
            <div className="pt-4 border-t border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <label className="inline-flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
                <input
                  type="checkbox"
                  checked={consentToStore}
                  onChange={(e) => setConsentToStore(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-950 text-purple-500 focus:ring-purple-500"
                />
                <span>Save prediction metadata to my account history (no raw inputs stored)</span>
              </label>

              <button
                type="submit"
                disabled={loading || schemaLoading}
                className="inline-flex items-center justify-center gap-2 px-6 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 disabled:opacity-50 text-white font-bold text-sm shadow-lg shadow-purple-500/20 transition"
              >
                {loading ? (
                  <>
                    <RefreshCw className="w-4 h-4 animate-spin" />
                    Running Inference...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Run Alzheimer&apos;s Inference
                  </>
                )}
              </button>
            </div>
          </div>

          {error && (
            <div className="p-4 rounded-2xl bg-rose-950/50 border border-rose-800 text-xs text-rose-300">
              {error}
            </div>
          )}
        </form>

        {/* Results Panel */}
        <div className="space-y-6">
          <div className="rounded-2xl bg-slate-900/80 border border-slate-800 p-6 space-y-5">
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              <Brain className="w-5 h-5 text-purple-400" />
              Inference Output
            </h2>

            {!result ? (
              <div className="py-12 text-center space-y-2">
                <p className="text-sm text-slate-400">
                  Configure parameters and run inference to view model probability and threshold comparison.
                </p>
                <p className="text-xs font-mono text-slate-500">
                  Active schema: {schema.length} features ({configuration})
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <div
                  className={`p-4 rounded-xl border ${
                    result.predicted_class === 1
                      ? 'bg-rose-950/40 border-rose-800/80'
                      : 'bg-emerald-950/40 border-emerald-800/80'
                  }`}
                >
                  <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                    Model Classification Output
                  </div>
                  <div className="text-xl font-extrabold text-white mt-1">
                    {result.predicted_label}
                  </div>
                  <div className="text-xs text-slate-300 mt-1 font-mono">
                    Positive Probability: {formatPct(result.positive_probability)}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
                    <div className="text-slate-500 font-mono">Architecture</div>
                    <div className="text-slate-100 font-semibold mt-0.5 truncate">
                      {result.model_architecture}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
                    <div className="text-slate-500 font-mono">Threshold</div>
                    <div className="text-slate-100 font-mono font-semibold mt-0.5">
                      {Number(result.classification_threshold).toFixed(4)}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
                    <div className="text-slate-500 font-mono">Negative Prob</div>
                    <div className="text-slate-100 font-mono font-semibold mt-0.5">
                      {formatPct(result.negative_probability)}
                    </div>
                  </div>
                  <div className="p-3 rounded-xl bg-slate-950/80 border border-slate-800">
                    <div className="text-slate-500 font-mono flex items-center gap-1">
                      <Clock className="w-3 h-3" /> Latency
                    </div>
                    <div className="text-slate-100 font-mono font-semibold mt-0.5">
                      {Number(result.inference_time_ms).toFixed(2)} ms
                    </div>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() =>
                    navigate('/alzheimers/explainability', {
                      state: { configuration, features: currentFeaturesPayload },
                    })
                  }
                  className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-sm transition"
                >
                  Generate SHAP Explanation
                  <ArrowRight className="w-4 h-4" />
                </button>

                <div className="grid grid-cols-2 gap-2.5">
                  <button
                    type="button"
                    onClick={() =>
                      printClinicalReportPdf({
                        diseaseTitle: "Alzheimer's Disease Detection",
                        predictedLabel: result.predicted_label,
                        isPositive: result.predicted_class === 1,
                        probability: result.positive_probability,
                        threshold: Number(result.classification_threshold).toFixed(4),
                        modelName: result.model_architecture,
                        framework: 'PyTorch + PennyLane',
                        latencyMs: Number(result.inference_time_ms).toFixed(2),
                        configuration: result.configuration,
                        features: currentFeaturesPayload,
                        disclaimer: result.research_disclaimer,
                      })
                    }
                    className="py-2.5 px-3 rounded-xl text-xs font-mono font-bold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition flex items-center justify-center gap-1.5"
                  >
                    <FileText className="w-3.5 h-3.5 text-purple-400" />
                    <span>Save PDF Report</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadClinicalReportFile(
                        {
                          diseaseTitle: "Alzheimer's Disease Detection",
                          predictedLabel: result.predicted_label,
                          isPositive: result.predicted_class === 1,
                          probability: result.positive_probability,
                          threshold: Number(result.classification_threshold).toFixed(4),
                          modelName: result.model_architecture,
                          framework: 'PyTorch + PennyLane',
                          latencyMs: Number(result.inference_time_ms).toFixed(2),
                          configuration: result.configuration,
                          features: currentFeaturesPayload,
                          disclaimer: result.research_disclaimer,
                        },
                        'quantummed-alzheimers-report'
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
        disease="alzheimers"
        configuration={configuration}
      />
    </div>
  );
}
