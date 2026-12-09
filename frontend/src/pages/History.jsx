import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import api from '../api/client';
import {
  History as HistoryIcon,
  FileText,
  Trash2,
  AlertCircle,
  CheckCircle,
  ExternalLink,
  RefreshCw,
  Search,
} from 'lucide-react';
import { formatPct, getParadigmBadgeColor } from '../utils/formatters';

export default function History() {
  const navigate = useNavigate();
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [diseaseFilter, setDiseaseFilter] = useState('');
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');

  const fetchHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const params = { limit: 30 };
      if (diseaseFilter) params.diseaseSlug = diseaseFilter;
      if (startDate) params.startDate = startDate;
      if (endDate) params.endDate = endDate;
      const res = await api.get('/history', { params });
      if (res.data.success) {
        const payload = res.data.data;
        setPredictions(Array.isArray(payload) ? payload : (payload?.predictions ?? []));
      }
    } catch (err) {
      console.error('History fetch error:', err);
      setError('Could not retrieve prediction history from server.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [diseaseFilter, startDate, endDate]);

  const handleDelete = async (id) => {
    if (!window.confirm('Delete this prediction record permanently?')) return;
    try {
      await api.delete(`/history/${id}`);
      setPredictions((prev) => prev.filter((p) => p._id !== id));
    } catch (err) {
      alert(err.response?.data?.error?.message || 'Failed to delete record.');
    }
  };

  const handleClearAll = async () => {
    if (!window.confirm('Permanently delete ALL prediction history for your account?')) return;
    try {
      await api.delete('/history');
      setPredictions([]);
    } catch (err) {
      alert(err.response?.data?.error?.message || 'Failed to clear history.');
    }
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
              Prediction History & Research Reports
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-xs font-mono font-bold bg-slate-800 text-slate-300 border border-slate-700">
              Audit Trail
            </span>
          </div>
          <p className="mt-1 text-xs sm:text-sm text-slate-400">
            Review past multi-disease inferences, explore feature attributions, and generate formal research summaries.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={diseaseFilter}
            onChange={(e) => setDiseaseFilter(e.target.value)}
            className="px-3 py-2 rounded-xl text-xs font-mono bg-slate-900 text-slate-200 border border-slate-700 focus:outline-none focus:border-cyan-500"
          >
            <option value="">All Diseases</option>
            <option value="breast-cancer-wdbc">Breast Cancer (WDBC)</option>
            <option value="cardiovascular">Cardiovascular</option>
            <option value="alzheimers">Alzheimer&apos;s</option>
          </select>
          <input
            type="date"
            value={startDate}
            onChange={(e) => setStartDate(e.target.value)}
            title="Start date"
            className="px-3 py-2 rounded-xl text-xs font-mono bg-slate-900 text-slate-200 border border-slate-700 focus:outline-none focus:border-cyan-500"
          />
          <input
            type="date"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
            title="End date"
            className="px-3 py-2 rounded-xl text-xs font-mono bg-slate-900 text-slate-200 border border-slate-700 focus:outline-none focus:border-cyan-500"
          />
          <button
            type="button"
            onClick={fetchHistory}
            disabled={loading}
            className="px-4 py-2 rounded-xl text-xs font-mono font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 flex items-center gap-2 transition"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          {predictions.length > 0 && (
            <button
              type="button"
              onClick={handleClearAll}
              className="px-4 py-2 rounded-xl text-xs font-mono font-semibold bg-rose-950/70 hover:bg-rose-900/70 text-rose-300 border border-rose-800 flex items-center gap-1.5 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear All
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-amber-950/40 border border-amber-800 text-xs text-amber-300">
          {error} (Results may be ephemeral if MongoDB is offline).
        </div>
      )}

      {/* History Table */}
      <div className="bg-slate-900/80 rounded-3xl border border-slate-800 overflow-hidden shadow-xl">
        {loading ? (
          <div className="py-20 flex flex-col items-center justify-center gap-3">
            <RefreshCw className="w-8 h-8 text-cyan-500 animate-spin" />
            <span className="text-xs font-mono text-slate-400">Loading prediction ledger...</span>
          </div>
        ) : predictions.length === 0 ? (
          <div className="py-20 text-center space-y-3">
            <HistoryIcon className="w-10 h-10 text-slate-600 mx-auto" />
            <h3 className="text-sm font-bold text-slate-300">No Historical Inferences Found</h3>
            <p className="text-xs text-slate-500 max-w-sm mx-auto">
              Run a classification in the Prediction Studio to generate persisted audit records and research summaries.
            </p>
            <button
              onClick={() => navigate('/predict')}
              className="mt-2 px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-xs"
            >
              Go to Prediction Studio
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-3 px-4">Timestamp</th>
                  <th className="py-3 px-4">Disease Module</th>
                  <th className="py-3 px-4">Model</th>
                  <th className="py-3 px-4">Paradigm</th>
                  <th className="py-3 px-4">Predicted Outcome</th>
                  <th className="py-3 px-4">Confidence</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {predictions.map((p) => (
                  <tr key={p._id || Math.random()} className="hover:bg-slate-800/40 transition">
                    <td className="py-3 px-4 text-slate-400">
                      {p.createdAt ? new Date(p.createdAt).toLocaleString() : 'Just now'}
                    </td>
                    <td className="py-3 px-4 text-white font-medium">{p.diseaseName || p.diseaseSlug}</td>
                    <td className="py-3 px-4 text-slate-300">{p.modelName || p.modelSlug}</td>
                    <td className="py-3 px-4">
                      <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${getParadigmBadgeColor(p.modelParadigm)}`}>
                        {p.modelParadigm}
                      </span>
                    </td>
                    <td className="py-3 px-4">
                      <span
                        className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold border ${
                          p.predictedClass === 'Malignant'
                            ? 'bg-rose-950/80 text-rose-400 border-rose-800'
                            : 'bg-emerald-950/80 text-emerald-400 border-emerald-800'
                        }`}
                      >
                        {p.predictedClass === 'Malignant' ? (
                          <AlertCircle className="w-3 h-3 text-rose-400" />
                        ) : (
                          <CheckCircle className="w-3 h-3 text-emerald-400" />
                        )}
                        <span>{p.predictedClass}</span>
                      </span>
                    </td>
                    <td className="py-3 px-4 font-bold text-white">
                      {formatPct(p.predictionScore)}
                    </td>
                    <td className="py-3 px-4 text-right space-x-2">
                      <button
                        onClick={() => navigate(`/reports/${p._id}`)}
                        className="p-1.5 rounded-lg text-slate-400 hover:text-cyan-400 hover:bg-slate-800 transition"
                        title="Generate / View Report"
                      >
                        <FileText className="w-4 h-4" />
                      </button>
                      <button
                        onClick={() => handleDelete(p._id)}
                        className="p-1.5 rounded-lg text-slate-400 hover:text-rose-400 hover:bg-slate-800 transition"
                        title="Delete Record"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
