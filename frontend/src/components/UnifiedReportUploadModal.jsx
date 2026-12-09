import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import api from '../api/client';
import {
  UploadCloud,
  FileText,
  X,
  RefreshCw,
  AlertCircle,
  CheckCircle2,
  Cpu,
  Heart,
  Brain,
  ArrowRight,
  Sparkles,
} from 'lucide-react';

const MODULE_META = [
  {
    id: 'breast-cancer-wdbc',
    name: 'Breast Cancer (WDBC)',
    path: '/predict',
    icon: Cpu,
    accent: 'text-cyan-400',
    borderActive: 'border-cyan-500 bg-cyan-950/30',
  },
  {
    id: 'cardiovascular',
    name: 'Cardiovascular Disease',
    path: '/cardiovascular/predict',
    icon: Heart,
    accent: 'text-rose-400',
    borderActive: 'border-rose-500 bg-rose-950/30',
  },
  {
    id: 'alzheimers',
    name: "Alzheimer's Disease",
    path: '/alzheimers/predict',
    icon: Brain,
    accent: 'text-purple-400',
    borderActive: 'border-purple-500 bg-purple-950/30',
  },
];

export default function UnifiedReportUploadModal({ isOpen, onClose }) {
  const navigate = useNavigate();
  const [dragOver, setDragOver] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [activeModule, setActiveModule] = useState('cardiovascular');
  const [editableCheckpoints, setEditableCheckpoints] = useState({});

  if (!isOpen) return null;

  const runUnifiedExtract = async (selectedFiles) => {
    const fileList = Array.from(selectedFiles || []).slice(0, 15);
    if (fileList.length === 0) return;
    setExtracting(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    fileList.forEach((f) => formData.append('reports', f));

    try {
      const res = await api.post('/reports/extract-batch', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      if (res.data?.success) {
        const data = res.data.data;
        setResult(data);
        setActiveModule(data.recommendedDisease || 'cardiovascular');
        const cpMap = {};
        for (const [k, mod] of Object.entries(data.modules || {})) {
          cpMap[k] = mod.checkpoints || [];
        }
        setEditableCheckpoints(cpMap);
      }
    } catch (err) {
      setError(
        err.response?.data?.error?.message ||
          'Failed to parse documents. Please sign in and upload valid PDF, TXT, CSV, or JSON reports.'
      );
    } finally {
      setExtracting(false);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files?.length) runUnifiedExtract(e.target.files);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files?.length) runUnifiedExtract(e.dataTransfer.files);
  };

  const handleCheckpointChange = (modId, key, val) => {
    setEditableCheckpoints((prev) => ({
      ...prev,
      [modId]: (prev[modId] || []).map((cp) =>
        cp.key === key ? { ...cp, value: val === '' ? '' : Number(val) } : cp
      ),
    }));
  };

  const handleOpenStudio = (modId) => {
    const meta = MODULE_META.find((m) => m.id === modId);
    if (!meta) return;
    const cps = editableCheckpoints[modId] || [];
    const extractedFeatures = {};
    cps.forEach((cp) => {
      if (cp.enabled !== false) extractedFeatures[cp.key] = cp.value;
    });

    onClose();
    navigate(meta.path, {
      state: {
        extractedFeatures,
        reportInfo: {
          fileName: result?.fileName,
          detectedFormat: result?.detectedFormat,
        },
      },
    });
  };

  const currentModuleData = result?.modules?.[activeModule];
  const currentCheckpoints = editableCheckpoints[activeModule] || [];

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto bg-slate-950/85 backdrop-blur-md flex items-center justify-center p-4">
      <div className="w-full max-w-4xl bg-slate-900 border border-slate-700 rounded-3xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Header */}
        <div className="p-5 sm:p-6 border-b border-slate-800 flex items-center justify-between bg-gradient-to-r from-slate-900 via-cyan-950/30 to-slate-900">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-2xl bg-cyan-950 border border-cyan-800 flex items-center justify-center text-cyan-400">
              <UploadCloud className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                Single-Step Multi-Disease Report Upload
                <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-cyan-950 text-cyan-300 border border-cyan-800">
                  ALL 3 MODELS
                </span>
              </h2>
              <p className="text-xs text-slate-400">
                Upload one PDF, TXT, CSV, or JSON report — auto-extracts Breast Cancer, Cardiovascular &amp; Alzheimer&apos;s features at once.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-8 h-8 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white flex items-center justify-center"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 sm:p-6 overflow-y-auto space-y-6 flex-1">
          {!result && (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={handleDrop}
              className={`border-2 border-dashed rounded-2xl p-8 text-center transition flex flex-col items-center justify-center gap-3 ${
                dragOver
                  ? 'border-cyan-400 bg-cyan-950/30'
                  : 'border-slate-700 hover:border-slate-600 bg-slate-950/60'
              }`}
            >
              {extracting ? (
                <>
                  <RefreshCw className="w-8 h-8 text-cyan-400 animate-spin" />
                  <p className="text-sm font-mono text-cyan-300">
                    Parsing document across Breast Cancer, Cardiovascular &amp; Alzheimer&apos;s...
                  </p>
                </>
              ) : (
                <>
                  <div className="w-12 h-12 rounded-2xl bg-slate-800 border border-slate-700 flex items-center justify-center">
                    <FileText className="w-6 h-6 text-cyan-400" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-slate-200">
                      Drop one or many PDFs, reports, or documents here (up to 15 at once)
                    </p>
                    <p className="text-xs text-slate-400 mt-1">
                      Merges all 6–7+ lab sheets automatically &bull; Supports PDF, TXT, CSV, JSON, PNG, JPG
                    </p>
                  </div>
                  <label className="cursor-pointer px-5 py-2.5 rounded-xl text-xs font-mono font-bold bg-cyan-500 hover:bg-cyan-400 text-slate-950 transition">
                    Select 1 or Many Files &amp; Auto-Extract
                    <input
                      type="file"
                      multiple
                      onChange={handleFileChange}
                      accept=".pdf,.png,.jpg,.jpeg,.webp,.txt,.csv,.json,.dcm"
                      className="hidden"
                    />
                  </label>
                </>
              )}
            </div>
          )}

          {error && (
            <div className="p-3.5 rounded-xl bg-rose-950/60 border border-rose-800 text-xs text-rose-300 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          )}

          {result && (
            <div className="space-y-5">
              {/* File Info & Uploaded Batch List */}
              <div className="p-4 rounded-2xl bg-slate-950 border border-slate-800 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    <span className="text-xs font-mono font-bold text-white">{result.fileName}</span>
                    <span className="text-[11px] font-mono text-slate-400">({result.detectedFormat})</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setResult(null)}
                    className="text-xs font-mono text-cyan-400 hover:text-cyan-300"
                  >
                    Upload More Files
                  </button>
                </div>
                {Array.isArray(result.files) && result.files.length > 1 && (
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {result.files.map((f, idx) => (
                      <span
                        key={`${f.fileName}-${idx}`}
                        className="px-2 py-0.5 rounded-lg bg-slate-900 border border-slate-800 text-[10px] font-mono text-slate-300"
                      >
                        {f.fileName}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* 3-Model Match Cards */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {MODULE_META.map((m) => {
                  const mod = result.modules?.[m.id];
                  const Icon = m.icon;
                  const isBest = result.recommendedDisease === m.id && (mod?.detectedCount || 0) > 0;
                  const isSelected = activeModule === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setActiveModule(m.id)}
                      className={`p-4 rounded-2xl border text-left transition ${
                        isSelected
                          ? m.borderActive
                          : 'bg-slate-950/80 border-slate-800 hover:border-slate-700'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <Icon className={`w-4 h-4 ${m.accent}`} />
                        {isBest && (
                          <span className="px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-emerald-950 text-emerald-300 border border-emerald-700 flex items-center gap-1">
                            <Sparkles className="w-2.5 h-2.5" /> BEST MATCH
                          </span>
                        )}
                      </div>
                      <div className="text-xs font-bold text-white mt-2">{m.name}</div>
                      <div className="text-[11px] font-mono text-slate-400 mt-1">
                        Detected: <span className="text-white font-bold">{mod?.detectedCount || 0}</span> / {mod?.totalFeatures || 0}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Editable Checkpoints Preview for Selected Model */}
              <div className="rounded-2xl bg-slate-950/80 border border-slate-800 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono text-slate-300 font-bold">
                    Extracted Features ({currentModuleData?.detectedCount || 0} detected from document)
                  </span>
                  <button
                    type="button"
                    onClick={() => handleOpenStudio(activeModule)}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-xs transition"
                  >
                    Open in {MODULE_META.find((m) => m.id === activeModule)?.name}
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2.5 max-h-60 overflow-y-auto pr-1">
                  {currentCheckpoints.map((cp) => (
                    <div
                      key={cp.key}
                      className={`p-2.5 rounded-xl border text-xs ${
                        cp.isDetected
                          ? 'bg-emerald-950/20 border-emerald-800/60'
                          : 'bg-slate-900/70 border-slate-800'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1 mb-1">
                        <span className="font-semibold text-slate-200 truncate">{cp.name}</span>
                        {cp.isDetected && (
                          <span className="text-[9px] font-mono text-emerald-400">DETECTED</span>
                        )}
                      </div>
                      <input
                        type="number"
                        step="any"
                        value={cp.value}
                        onChange={(e) => handleCheckpointChange(activeModule, cp.key, e.target.value)}
                        className="w-full px-2 py-1 rounded-lg bg-slate-950 border border-slate-800 text-xs font-mono text-white focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
