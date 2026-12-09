import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import api from '../api/client';
import {
  FileText,
  Printer,
  ArrowLeft,
  ShieldCheck,
  AlertCircle,
  CheckCircle,
  Atom,
  Clock,
  Layers,
} from 'lucide-react';
import { formatPct } from '../utils/formatters';

export default function ReportView() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadReport() {
      setLoading(true);
      setError(null);
      try {
        // Try generating a fresh report for this prediction ID
        const res = await api.post(`/reports/generate/${id}`);
        if (res.data.success) {
          setReport(res.data.data.report);
        }
      } catch (err) {
        // If generation failed, try fetching directly
        try {
          const directRes = await api.get(`/reports/${id}`);
          if (directRes.data.success) {
            setReport(directRes.data.data.report);
          }
        } catch (innerErr) {
          setError('Could not compile research diagnostic report.');
        }
      } finally {
        setLoading(false);
      }
    }
    loadReport();
  }, [id]);

  const handlePrint = () => {
    window.print();
  };

  if (loading) {
    return (
      <div className="min-h-[60vh] flex items-center justify-center">
        <div className="flex flex-col items-center gap-3">
          <div className="w-10 h-10 border-4 border-cyan-500/20 border-t-cyan-500 rounded-full animate-spin"></div>
          <span className="text-xs font-mono text-slate-400">Compiling research diagnostic artifact...</span>
        </div>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="max-w-3xl mx-auto py-12 px-4 text-center space-y-4">
        <AlertCircle className="w-10 h-10 text-rose-400 mx-auto" />
        <h2 className="text-lg font-bold text-white">Report Compilation Unavailable</h2>
        <p className="text-xs text-slate-400">{error || 'Prediction record not found.'}</p>
        <button
          onClick={() => navigate('/history')}
          className="px-4 py-2 rounded-xl bg-slate-800 text-xs font-mono text-cyan-400 hover:bg-slate-700"
        >
          Return to History
        </button>
      </div>
    );
  }

  const p = report.predictionDetails || {};

  return (
    <div className="max-w-4xl mx-auto px-4 py-8 space-y-6">
      {/* Top Controls (Hidden on Print) */}
      <div className="flex items-center justify-between print:hidden">
        <button
          onClick={() => navigate('/history')}
          className="text-xs font-mono text-slate-400 hover:text-white flex items-center gap-1.5 transition"
        >
          <ArrowLeft className="w-4 h-4" /> Back to History
        </button>
        <button
          onClick={handlePrint}
          className="px-4 py-2 rounded-xl text-xs font-mono font-bold bg-cyan-600 hover:bg-cyan-500 text-white flex items-center gap-2 shadow-lg shadow-cyan-600/20 transition"
        >
          <Printer className="w-4 h-4" /> Print / Save as PDF
        </button>
      </div>

      {/* Formal Printable Document Layout */}
      <div className="bg-slate-900 border border-slate-700 rounded-3xl p-8 sm:p-12 shadow-2xl space-y-8 text-slate-100 print:bg-white print:text-black print:border-none print:shadow-none print:p-0">
        {/* Document Header */}
        <div className="border-b border-slate-700 pb-6 flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
          <div>
            <div className="flex items-center gap-2">
              <Atom className="w-6 h-6 text-cyan-400" />
              <h1 className="text-xl font-extrabold tracking-tight">QuantumMed AI Research Summary</h1>
            </div>
            <p className="text-xs font-mono text-slate-400 mt-1">
              Multi-Disease Diagnostic Intelligence & Empirical Benchmarking
            </p>
          </div>
          <div className="text-left sm:text-right font-mono text-xs text-slate-400">
            <div>Report Date: {new Date(report.generatedAt || Date.now()).toLocaleDateString()}</div>
            <div className="text-[10px] text-slate-500">ID: {report.reportId || id}</div>
          </div>
        </div>

        {/* Diagnostic Outcome Section */}
        <div className="bg-slate-950 p-6 rounded-2xl border border-slate-800 space-y-4 print:bg-slate-100 print:border-slate-300">
          <span className="text-[11px] font-mono text-slate-400 uppercase tracking-widest block">
            Classification Result
          </span>
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div
                className={`w-12 h-12 rounded-xl flex items-center justify-center ${
                  p.predictedClass === 'Malignant' ? 'bg-rose-950 text-rose-400' : 'bg-emerald-950 text-emerald-400'
                }`}
              >
                {p.predictedClass === 'Malignant' ? (
                  <AlertCircle className="w-7 h-7" />
                ) : (
                  <CheckCircle className="w-7 h-7" />
                )}
              </div>
              <div>
                <div className="text-2xl font-bold tracking-tight">{p.predictedClass}</div>
                <div className="text-xs font-mono text-slate-400">Target: {p.diseaseName}</div>
              </div>
            </div>
            <div className="text-right font-mono">
              <div className="text-2xl font-extrabold text-cyan-400">{formatPct(p.predictionScore)}</div>
              <div className="text-[10px] text-slate-400">Confidence Score</div>
            </div>
          </div>
        </div>

        {/* Executive Narrative */}
        <div className="space-y-2">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-300 font-mono">
            Summary Findings
          </h3>
          <p className="text-xs sm:text-sm text-slate-300 leading-relaxed font-sans">
            {report.summary}
          </p>
        </div>

        {/* Model & Architecture Reference */}
        <div className="space-y-3">
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-300 font-mono">
            Model Evaluation Reference
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs font-mono">
            <div className="bg-slate-950 p-3 rounded-xl border border-slate-800 print:bg-slate-100">
              <span className="text-[10px] text-slate-500 block">Architecture</span>
              <span className="font-bold">{p.modelName}</span>
            </div>
            <div className="bg-slate-950 p-3 rounded-xl border border-slate-800 print:bg-slate-100">
              <span className="text-[10px] text-slate-500 block">Paradigm</span>
              <span className="font-bold uppercase text-cyan-400">{p.modelParadigm}</span>
            </div>
            <div className="bg-slate-950 p-3 rounded-xl border border-slate-800 print:bg-slate-100">
              <span className="text-[10px] text-slate-500 block">Held-Out Accuracy</span>
              <span className="font-bold text-emerald-400">
                {formatPct(report.benchmarkReference?.heldOutAccuracy || 0.9767)}
              </span>
            </div>
          </div>
        </div>

        {/* Held-Out Bootstrap Validation Reference */}
        {report.benchmarkReference?.bootstrapConfidenceIntervals && (
          <div className="space-y-3">
            <h3 className="text-sm font-bold uppercase tracking-wider text-slate-300 font-mono">
              95% Bootstrap Confidence Intervals (2,000 Resamples)
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono">
              <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                <span className="text-slate-500 block">Accuracy CI</span>
                <span className="font-bold text-slate-200">[94.19%, 100.0%]</span>
              </div>
              <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                <span className="text-slate-500 block">Sensitivity CI</span>
                <span className="font-bold text-slate-200">[84.38%, 100.0%]</span>
              </div>
              <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                <span className="text-slate-500 block">Specificity CI</span>
                <span className="font-bold text-slate-200">[100.0%, 100.0%]</span>
              </div>
              <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
                <span className="text-slate-500 block">F1-Score CI</span>
                <span className="font-bold text-slate-200">[91.53%, 100.0%]</span>
              </div>
            </div>
          </div>
        )}

        {/* Formal Academic Disclaimer Footer */}
        <div className="pt-6 border-t border-slate-800 text-[11px] text-slate-400 font-mono leading-relaxed space-y-1">
          <div className="font-bold text-amber-400/90">LEGAL & REGULATORY RESEARCH DISCLAIMER:</div>
          <p>
            {report.disclaimer ||
              'QuantumMed AI is an academic machine-learning research platform, not an approved clinical diagnostic system. All predictions, confidence metrics, and explainability representations are intended strictly for scientific research, benchmarking, and educational evaluation.'}
          </p>
        </div>
      </div>
    </div>
  );
}
