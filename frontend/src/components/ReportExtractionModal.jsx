import React, { useState } from 'react';
import api from '../api/client';
import {
  UploadCloud,
  FileText,
  Image,
  CheckCircle2,
  AlertCircle,
  Sparkles,
  Layers,
  Star,
  Check,
  X,
  RefreshCw,
  Sliders,
  ChevronRight,
  Info,
  Activity,
} from 'lucide-react';

const SAMPLE_PATHOLOGY_REPORT = `CLINICAL PATHOLOGY & CYTOLOGY EXAMINATION REPORT
Memorial Quantum Oncology & Molecular Diagnostics Center
Patient ID: QM-2026-FNA-0842
Examination Date: 2026-11-20
Specimen: Left breast fine-needle aspirate (FNA) nuclear cytology
Clinical Indication: Palpable nodule in upper-outer quadrant (UOQ), Left Breast
Radiological Correlation: BI-RADS Category 4B (Suspicious lesion)
Lesion Size: 1.85 cm max diameter

DIGITAL COMPUTERIZED NUCLEAR MORPHOMETRY (Wisconsin WDBC Protocol):
- Nuclear Mean Radius: 17.99 mm
- Nuclear Mean Texture: 10.38 gray-scale sd
- Nuclear Mean Perimeter: 122.80 mm
- Nuclear Mean Area: 1001.0 mm²
- Nuclear Mean Smoothness: 0.1184 ratio
- Nuclear Mean Compactness: 0.2776 ratio
- Nuclear Mean Concavity: 0.3001 ratio
- Nuclear Mean Concave Points: 0.1471 ratio
- Nuclear Mean Symmetry: 0.2419 ratio
- Nuclear Mean Fractal Dimension: 0.0787 ratio

VARIANCE & EXTREME CONTOUR ANALYSIS (Worst / SE):
- Worst Radius: 25.38 mm
- Worst Texture: 17.33 gray-scale
- Worst Perimeter: 184.60 mm
- Worst Area: 2019.0 mm²
- Worst Smoothness: 0.1622
- Radius SE: 1.0950 mm
- Perimeter SE: 8.589 mm
- Area SE: 153.4 mm²
- Concave Points SE: 0.01587

Pathologist Impression: High-grade cellular dysmorphism with significant perimeter irregularity. Nuclear pleomorphism warrants multi-paradigm quantum-classical algorithmic cross-validation.`;

const SAMPLE_MRI_REPORT = `MAGNETIC RESONANCE IMAGING (BREAST MRI & RADIOMICS REPORT)
Department of Radiology & Advanced Neuroimaging
Examination: Dynamic Contrast-Enhanced Breast MRI (Bilateral)
Indication: Dense tissue lesion evaluation; high-risk screening
Findings: Irregular heterogeneously enhancing mass in Right Breast.
BI-RADS Assessment: BI-RADS Category 4A
Tumor Size: 14.5 mm (1.45 cm)

NUCLEAR MORPHOMETRIC & VOXEL SEGMENTATION:
Mean Radius: 13.54 mm
Mean Texture: 14.36 gray-scale
Mean Perimeter: 87.46 mm
Mean Area: 566.3 mm²
Mean Smoothness: 0.09779
Mean Compactness: 0.08129
Mean Concavity: 0.06664
Mean Concave Points: 0.04781
Mean Symmetry: 0.1885
Mean Fractal Dimension: 0.05766

Radiomics Note: Smooth circumscribed borders without significant invasion. Morphological characteristics lean toward fibroadenomatous benign architecture.`;

const SAMPLE_CARDIO_REPORT = `CARDIOLOGY & METABOLIC RISK ASSESSMENT REPORT
QuantumMed Preventive Cardiology Clinic
Patient ID: QM-2026-CV-1194
Age: 58 years
Gender: Male
Height: 175 cm
Weight: 86 kg
Blood Pressure: 148/94 mmHg
Total Cholesterol: 248 mg/dL (Well Above Normal)
Fasting Glucose: 132 mg/dL (Above Normal)
Smoking: Yes
Alcohol Intake: No
Physical Activity: No

Clinical Note: Elevated systolic/diastolic blood pressure with hyperlipidemia and impaired fasting glucose.`;

const SAMPLE_ALZHEIMERS_REPORT = `NEUROCOGNITIVE & MEMORY CLINIC ASSESSMENT REPORT
QuantumMed Translational Neuroimaging Center
Patient ID: QM-2026-AD-0412
Age: 78 years
Gender: Female
Ethnicity: 0
Education Level: 1
BMI: 26.8 kg/m²
Smoking: No
Alcohol Consumption: 2.0
Physical Activity: 2.5
Diet Quality: 5.5
Sleep Quality: 5.2
Family History of Alzheimer's: Yes
Cardiovascular Disease: No
Diabetes: No
Depression: Yes
Head Injury: No
Hypertension: Yes
Systolic BP: 144 mmHg
Diastolic BP: 88 mmHg
Total Cholesterol: 224 mg/dL
LDL Cholesterol: 142 mg/dL
HDL Cholesterol: 48 mg/dL
Triglycerides: 170 mg/dL
MMSE Score: 17
Functional Assessment: 4.2
ADL Score: 4.8
Memory Complaints: Yes
Behavioral Problems: No
Confusion: Yes
Disorientation: No
Personality Changes: No
Difficulty Completing Tasks: Yes
Forgetfulness: Yes`;

export default function ReportExtractionModal({
  isOpen,
  onClose,
  onApplyFeatures,
  disease = 'breast-cancer-wdbc',
  configuration = 'full_assessment',
}) {
  const [file, setFile] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [extractError, setExtractError] = useState(null);
  const [extractionResult, setExtractionResult] = useState(null);

  // Checkpoint editable state
  const [checkpoints, setCheckpoints] = useState([]);
  const [selectedCategory, setSelectedCategory] = useState('All');

  // Feedback state
  const [feedbackRating, setFeedbackRating] = useState(5);
  const [feedbackStatus, setFeedbackStatus] = useState('verified');
  const [clinicalNotes, setClinicalNotes] = useState('');
  const [feedbackSubmitted, setFeedbackSubmitted] = useState(false);
  const [submittingFeedback, setSubmittingFeedback] = useState(false);

  if (!isOpen) return null;

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      const selected = Array.from(e.target.files).slice(0, 15);
      setFile(selected[0]);
      setExtractError(null);
      executeExtraction(selected);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const dropped = Array.from(e.dataTransfer.files).slice(0, 15);
      setFile(dropped[0]);
      setExtractError(null);
      executeExtraction(dropped);
    }
  };

  const executeExtraction = async (filesToUpload) => {
    const list = Array.isArray(filesToUpload)
      ? filesToUpload
      : filesToUpload
      ? [filesToUpload]
      : file
      ? [file]
      : [];
    if (list.length === 0) {
      setExtractError('Please select or drop one or more medical report files first.');
      return;
    }

    setExtracting(true);
    setExtractError(null);

    const formData = new FormData();
    list.forEach((f) => formData.append('reports', f));
    formData.append('disease', disease);
    if (disease === 'alzheimers') {
      formData.append('configuration', configuration);
    }

    try {
      const res = await api.post('/reports/extract-batch', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      if (res.data.success) {
        setExtractionResult(res.data.data);
        setCheckpoints(res.data.data.checkpoints || []);
      }
    } catch (err) {
      console.error('Report extraction failed:', err);
      const msg =
        err.response?.data?.error?.message ||
        'Extraction engine encountered an issue parsing these files. Please verify format.';
      setExtractError(msg);
    } finally {
      setExtracting(false);
    }
  };

  const handleLoadSample = (sampleText, sampleFilename) => {
    const blob = new Blob([sampleText], { type: 'text/plain' });
    const sampleFile = new File([blob], sampleFilename, { type: 'text/plain' });
    setFile(sampleFile);
    executeExtraction(sampleFile);
  };

  const handleCheckpointToggle = (key) => {
    setCheckpoints((prev) =>
      prev.map((cp) => (cp.key === key ? { ...cp, enabled: !cp.enabled } : cp))
    );
  };

  const handleCheckpointValueChange = (key, newVal) => {
    setCheckpoints((prev) =>
      prev.map((cp) =>
        cp.key === key ? { ...cp, value: newVal === '' ? '' : Number(newVal) } : cp
      )
    );
  };

  const handleApply = () => {
    const finalFeatures = {};
    checkpoints.forEach((cp) => {
      if (cp.enabled) {
        finalFeatures[cp.key] = cp.value;
      }
    });

    onApplyFeatures(finalFeatures, {
      fileName: extractionResult?.fileName,
      detectedFormat: extractionResult?.detectedFormat,
      metadata: extractionResult?.clinicalMetadata,
    });
    onClose();
  };

  const handleSubmitFeedback = async () => {
    setSubmittingFeedback(true);
    try {
      await api.post('/reports/feedback', {
        reportFileName: extractionResult?.fileName || 'report.pdf',
        rating: feedbackRating,
        status: feedbackStatus,
        clinicalNotes,
        modifiedFeatures: checkpoints.filter((cp) => cp.enabled),
      });
      setFeedbackSubmitted(true);
    } catch (err) {
      console.error('Feedback recording failed:', err);
    } finally {
      setSubmittingFeedback(false);
    }
  };

  const categories = ['All', ...new Set(checkpoints.map((cp) => cp.category).filter(Boolean))];
  const filteredCheckpoints =
    selectedCategory === 'All'
      ? checkpoints
      : checkpoints.filter((cp) => cp.category === selectedCategory);

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-slate-950/80 backdrop-blur-md flex items-center justify-center p-3 sm:p-6">
      <div className="relative w-full max-w-4xl bg-slate-900 border border-slate-700/80 rounded-3xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Header */}
        <div className="p-5 sm:p-6 border-b border-slate-800 flex items-center justify-between bg-gradient-to-r from-slate-900 via-indigo-950/30 to-slate-900">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-2xl bg-cyan-950 border border-cyan-800 flex items-center justify-center text-cyan-400">
              <UploadCloud className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <span>Clinical Report & Scan Data Extractor</span>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-cyan-950 text-cyan-400 border border-cyan-800">
                  AI OCR Engine
                </span>
              </h2>
              <p className="text-xs text-slate-400">
                {disease === 'cardiovascular'
                  ? 'Upload cardiology lab sheets, ECG/BP summaries, or JSON/CSV files to auto-populate 11 cardiovascular biomarkers.'
                  : disease === 'alzheimers'
                  ? `Upload neurocognitive, lipid, or clinical assessment reports to auto-populate Alzheimer's (${configuration}) features.`
                  : 'Upload biopsy PDFs, mammograms, MRI reports, or lab sheets to auto-populate 30 WDBC morphometrics.'}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white flex items-center justify-center transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-5 sm:p-6 overflow-y-auto space-y-6 flex-1">
          {/* File Upload Dropzone */}
          {!extractionResult && (
            <div className="space-y-4">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragOver(true);
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                className={`border-2 border-dashed rounded-2xl p-6 sm:p-8 text-center transition flex flex-col items-center justify-center gap-3 ${
                  dragOver
                    ? 'border-cyan-400 bg-cyan-950/30'
                    : 'border-slate-700 hover:border-slate-600 bg-slate-950/60'
                }`}
              >
                <div className="w-12 h-12 rounded-2xl bg-slate-800/80 border border-slate-700 flex items-center justify-center text-slate-300">
                  <FileText className="w-6 h-6 text-cyan-400" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-slate-200">
                    Drag and drop your clinical document or scan here
                  </p>
                  <p className="text-xs text-slate-400 mt-1">
                    Supports <span className="text-cyan-400 font-mono">PDF, PNG, JPG, MRI, TXT, CSV, DICOM</span> (Max 30MB)
                  </p>
                </div>

                <div className="flex items-center gap-3 mt-1">
                  <label className="cursor-pointer px-4 py-2 rounded-xl text-xs font-mono font-bold bg-cyan-500 hover:bg-cyan-400 text-slate-950 transition">
                    Browse 1 or Many Files
                    <input
                      type="file"
                      multiple
                      onChange={handleFileChange}
                      accept=".pdf,.png,.jpg,.jpeg,.webp,.txt,.csv,.json,.dcm"
                      className="hidden"
                    />
                  </label>
                  {file && (
                    <span className="text-xs font-mono text-emerald-400 flex items-center gap-1">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      {file.name}
                    </span>
                  )}
                </div>
              </div>

              {/* Sample Presets to test instantly */}
              <div className="bg-slate-950/70 p-4 rounded-2xl border border-slate-800 space-y-2.5">
                <div className="text-xs font-mono text-slate-400 flex items-center gap-1.5">
                  <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                  <span>Or test automated extraction with realistic sample clinical reports:</span>
                </div>
                <div className="flex flex-wrap gap-2.5">
                  {disease === 'cardiovascular' ? (
                    <button
                      type="button"
                      onClick={() => handleLoadSample(SAMPLE_CARDIO_REPORT, 'sample_cardiology_report.txt')}
                      className="px-3 py-1.5 rounded-xl text-xs font-mono font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition flex items-center gap-1.5"
                    >
                      <Activity className="w-3.5 h-3.5 text-rose-400" />
                      Load Sample Cardiology &amp; Lipid Report
                    </button>
                  ) : disease === 'alzheimers' ? (
                    <button
                      type="button"
                      onClick={() => handleLoadSample(SAMPLE_ALZHEIMERS_REPORT, 'sample_neurocognitive_report.txt')}
                      className="px-3 py-1.5 rounded-xl text-xs font-mono font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition flex items-center gap-1.5"
                    >
                      <FileText className="w-3.5 h-3.5 text-purple-400" />
                      Load Sample Neurocognitive &amp; Memory Report
                    </button>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => handleLoadSample(SAMPLE_PATHOLOGY_REPORT, 'sample_fna_biopsy_report.pdf')}
                        className="px-3 py-1.5 rounded-xl text-xs font-mono font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition flex items-center gap-1.5"
                      >
                        <FileText className="w-3.5 h-3.5 text-rose-400" />
                        Load Sample FNA Biopsy Report (Malignant Lesion)
                      </button>
                      <button
                        type="button"
                        onClick={() => handleLoadSample(SAMPLE_MRI_REPORT, 'sample_breast_mri_radiomics.pdf')}
                        className="px-3 py-1.5 rounded-xl text-xs font-mono font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition flex items-center gap-1.5"
                      >
                        <Activity className="w-3.5 h-3.5 text-emerald-400" />
                        Load Sample Breast MRI Radiomics (Benign Mass)
                      </button>
                    </>
                  )}
                </div>
              </div>

              {extractError && (
                <div className="p-3.5 rounded-xl bg-rose-950/60 border border-rose-800 text-xs text-rose-300 flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
                  <span>{extractError}</span>
                </div>
              )}

              {/* Action Button */}
              {file && (
                <div className="flex justify-end pt-2">
                  <button
                    type="button"
                    onClick={() => executeExtraction()}
                    disabled={extracting}
                    className="px-5 py-2.5 rounded-xl font-bold text-xs font-mono bg-cyan-500 hover:bg-cyan-400 text-slate-950 transition flex items-center gap-2 disabled:opacity-50"
                  >
                    {extracting ? (
                      <>
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        <span>Parsing Clinical Document...</span>
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-4 h-4" />
                        <span>Extract Medical Morphometrics</span>
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Extraction Review & Checkpoint Panel */}
          {extractionResult && (
            <div className="space-y-6">
              {/* Report Summary Card */}
              <div className="bg-gradient-to-r from-slate-950 via-slate-900 to-slate-950 p-4 sm:p-5 rounded-2xl border border-cyan-800/40 space-y-3">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-emerald-950 text-emerald-400 border border-emerald-800">
                      PARSED
                    </span>
                    <span className="text-sm font-bold text-white font-mono truncate">
                      {extractionResult.fileName}
                    </span>
                  </div>
                  <div className="text-xs font-mono text-cyan-400">
                    Format: {extractionResult.detectedFormat}
                  </div>
                </div>

                {/* Clinical Metadata Chips */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-xs font-mono">
                  <div className="bg-slate-900 p-2.5 rounded-xl border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">BI-RADS Score</span>
                    <span className="text-white font-bold">{extractionResult.clinicalMetadata?.birads || 'Not Specified'}</span>
                  </div>
                  <div className="bg-slate-900 p-2.5 rounded-xl border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">Lesion Size</span>
                    <span className="text-white font-bold">{extractionResult.clinicalMetadata?.tumorSize || 'N/A'}</span>
                  </div>
                  <div className="bg-slate-900 p-2.5 rounded-xl border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">Laterality</span>
                    <span className="text-white font-bold">{extractionResult.clinicalMetadata?.laterality || 'Unspecified'}</span>
                  </div>
                  <div className="bg-slate-900 p-2.5 rounded-xl border border-slate-800">
                    <span className="text-[10px] text-slate-500 block">Detected Points</span>
                    <span className={`font-bold ${extractionResult.detectedCount > 0 ? 'text-emerald-400' : 'text-amber-400'}`}>
                      {extractionResult.detectedCount} / {extractionResult.totalFeatures || checkpoints.length} Checkpoints
                    </span>
                  </div>
                </div>

                {extractionResult.detectedCount === 0 && (
                  <div className="p-3 rounded-xl bg-amber-950/50 border border-amber-800/70 text-xs text-amber-200 flex items-start gap-2">
                    <AlertCircle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                    <span>
                      No matching clinical measurements were detected in this file (baseline values are pre-filled below). If this is a scanned image or non-text PDF, try uploading a text-based PDF, <code>.txt</code>, <code>.csv</code>, or <code>.json</code> report, or edit the values manually below.
                    </span>
                  </div>
                )}
              </div>

              {/* Checkpoint Category Navigation */}
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <div className="flex flex-wrap gap-2">
                  {categories.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setSelectedCategory(cat)}
                      className={`px-3 py-1 rounded-lg text-xs font-mono transition ${
                        selectedCategory === cat
                          ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/50'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {cat}
                    </button>
                  ))}
                </div>
                <span className="text-xs font-mono text-slate-500">
                  {checkpoints.filter((cp) => cp.enabled).length} Enabled
                </span>
              </div>

              {/* Checkpoints Grid & Editor */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 max-h-[300px] overflow-y-auto pr-1">
                {filteredCheckpoints.map((cp) => (
                  <div
                    key={cp.key}
                    className={`p-3 rounded-xl border transition space-y-2 ${
                      cp.enabled
                        ? 'bg-slate-950/80 border-slate-800 focus-within:border-cyan-500/60'
                        : 'bg-slate-950/30 border-slate-900 opacity-60'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <label className="flex items-center gap-2 cursor-pointer text-xs font-semibold text-slate-200">
                        <input
                          type="checkbox"
                          checked={cp.enabled}
                          onChange={() => handleCheckpointToggle(cp.key)}
                          className="rounded border-slate-700 bg-slate-900 text-cyan-500 focus:ring-0"
                        />
                        <span className="truncate">{cp.name}</span>
                      </label>
                      <span
                        className={`text-[9px] font-mono px-1.5 py-0.5 rounded border ${
                          cp.confidence >= 0.9
                            ? 'bg-emerald-950 text-emerald-300 border-emerald-800'
                            : cp.confidence >= 0.7
                            ? 'bg-cyan-950 text-cyan-300 border-cyan-800'
                            : 'bg-slate-900 text-slate-400 border-slate-800'
                        }`}
                      >
                        {Math.round(cp.confidence * 100)}% match
                      </span>
                    </div>

                    <div className="flex items-center gap-2">
                      <input
                        type="number"
                        step="any"
                        value={cp.value ?? ''}
                        disabled={!cp.enabled}
                        onChange={(e) => handleCheckpointValueChange(cp.key, e.target.value)}
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1 text-xs font-mono text-white focus:outline-none focus:border-cyan-500 disabled:opacity-50"
                      />
                      <span className="text-[10px] font-mono text-slate-400 w-16 text-right truncate">
                        {cp.unit}
                      </span>
                    </div>

                    {cp.sourceSnippet && (
                      <p className="text-[10px] text-slate-500 font-mono truncate" title={cp.sourceSnippet}>
                        Source: {cp.sourceSnippet}
                      </p>
                    )}
                  </div>
                ))}
              </div>

              {/* User Feedback & Clinical Validation Section */}
              <div className="p-4 rounded-2xl bg-slate-950 border border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Sliders className="w-4 h-4 text-cyan-400" />
                    <span className="text-xs font-bold text-white font-mono">
                      Clinician / User Extraction Feedback
                    </span>
                  </div>
                  {/* Star Rating */}
                  <div className="flex items-center gap-1">
                    {[1, 2, 3, 4, 5].map((star) => (
                      <button
                        key={star}
                        type="button"
                        onClick={() => setFeedbackRating(star)}
                        className={`p-0.5 transition ${
                          feedbackRating >= star ? 'text-amber-400' : 'text-slate-600'
                        }`}
                      >
                        <Star className="w-3.5 h-3.5 fill-current" />
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[10px] font-mono text-slate-400 mb-1">
                      Extraction Accuracy Status
                    </label>
                    <select
                      value={feedbackStatus}
                      onChange={(e) => setFeedbackStatus(e.target.value)}
                      className="w-full bg-slate-900 border border-slate-800 rounded-xl px-3 py-1.5 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                    >
                      <option value="verified">Verified Accurate (Direct Extraction)</option>
                      <option value="adjusted">Adjusted / Fine-Tuned by User</option>
                      <option value="partially_detected">Partial Match (Some Missing)</option>
                      <option value="unclear_report">Unclear / Poor Scanned Quality</option>
                    </select>
                  </div>

                  <div>
                    <label className="block text-[10px] font-mono text-slate-400 mb-1">
                      Clinical Notes & Morphometry Corrections
                    </label>
                    <input
                      type="text"
                      placeholder="e.g. Fine-tuned perimeter based on ultrasound micrometry."
                      value={clinicalNotes}
                      onChange={(e) => setClinicalNotes(e.target.value)}
                      className="w-full bg-slate-900 border border-slate-800 rounded-xl px-3 py-1.5 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                    />
                  </div>
                </div>

                <div className="flex justify-between items-center pt-1">
                  <span className="text-[10px] font-mono text-slate-500">
                    Feedback helps calibrate our quantum-classical preprocessor.
                  </span>
                  <button
                    type="button"
                    onClick={handleSubmitFeedback}
                    disabled={submittingFeedback || feedbackSubmitted}
                    className="px-3 py-1 rounded-lg text-xs font-mono font-medium bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition disabled:opacity-50"
                  >
                    {feedbackSubmitted ? 'Feedback Recorded ✓' : 'Submit Feedback'}
                  </button>
                </div>
              </div>

              {/* Action Buttons */}
              <div className="flex items-center justify-between pt-2 border-t border-slate-800">
                <button
                  type="button"
                  onClick={() => {
                    setExtractionResult(null);
                    setFile(null);
                  }}
                  className="px-4 py-2 rounded-xl text-xs font-mono text-slate-400 hover:text-white transition"
                >
                  Upload Another Document
                </button>
                <button
                  type="button"
                  onClick={handleApply}
                  className="px-6 py-2.5 rounded-xl font-bold text-xs font-mono bg-gradient-to-r from-cyan-500 to-teal-500 hover:from-cyan-400 hover:to-teal-400 text-slate-950 shadow-lg shadow-cyan-500/25 transition flex items-center gap-2"
                >
                  <Check className="w-4 h-4" />
                  <span>Apply Extracted Values to Prediction Studio</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
