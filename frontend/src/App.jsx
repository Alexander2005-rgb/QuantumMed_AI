import React from 'react';
import { BrowserRouter, Routes, Route, Link } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';

// Components
import Navbar from './components/Navbar';
import DisclaimerBanner from './components/DisclaimerBanner';
import ProtectedRoute from './components/ProtectedRoute';

// Pages
import Dashboard from './pages/Dashboard';
import PredictStudio from './pages/PredictStudio';
import ExplainabilityStudio from './pages/ExplainabilityStudio';
import CardioPredictStudio from './pages/CardioPredictStudio';
import CardioExplainabilityStudio from './pages/CardioExplainabilityStudio';
import AlzheimersPredictStudio from './pages/AlzheimersPredictStudio';
import AlzheimersExplainabilityStudio from './pages/AlzheimersExplainabilityStudio';
import HumanBodyExplorer from './pages/HumanBodyExplorer';
import Benchmarking from './pages/Benchmarking';
import ModelComparison from './pages/ModelComparison';
import QuantumResearch from './pages/QuantumResearch';
import ResearcherDashboard from './pages/ResearcherDashboard';
import AdminDashboard from './pages/AdminDashboard';
import History from './pages/History';
import ReportView from './pages/ReportView';
import Login from './pages/Login';
import Register from './pages/Register';

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <div className="min-h-screen text-slate-100 flex flex-col font-sans relative">
          {/* Research Disclaimer Header */}
          <DisclaimerBanner />

          {/* Navigation Bar */}
          <Navbar />

          {/* Main Content Area */}
          <main className="flex-1">
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/predict" element={<PredictStudio />} />
              <Route path="/explainability" element={<ExplainabilityStudio />} />
              <Route path="/cardiovascular/predict" element={<CardioPredictStudio />} />
              <Route path="/cardiovascular/explainability" element={<CardioExplainabilityStudio />} />
              <Route path="/alzheimers/predict" element={<AlzheimersPredictStudio />} />
              <Route path="/alzheimers/explainability" element={<AlzheimersExplainabilityStudio />} />
              <Route path="/body-explorer" element={<HumanBodyExplorer />} />
              <Route path="/comparison" element={<ModelComparison />} />
              <Route path="/quantum" element={<QuantumResearch />} />
              <Route path="/benchmarking" element={<Benchmarking />} />
              
              {/* Dedicated Researcher Workspace (Restricted to researcher & admin roles) */}
              <Route
                path="/research"
                element={
                  <ProtectedRoute allowedRoles={['researcher', 'admin']}>
                    <ResearcherDashboard />
                  </ProtectedRoute>
                }
              />

              {/* Dedicated Administrator Console (Restricted strictly to admin role) */}
              <Route
                path="/admin"
                element={
                  <ProtectedRoute allowedRoles={['admin']}>
                    <AdminDashboard />
                  </ProtectedRoute>
                }
              />

              <Route
                path="/history"
                element={
                  <ProtectedRoute>
                    <History />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/reports/:id"
                element={
                  <ProtectedRoute>
                    <ReportView />
                  </ProtectedRoute>
                }
              />
              <Route path="/login" element={<Login />} />
              <Route path="/register" element={<Register />} />
            </Routes>
          </main>

          {/* Academic Research Footer */}
          <footer className="border-t border-white/[0.06] bg-slate-950/80 backdrop-blur-md py-6 mt-12">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
              <div className="font-mono flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-cyan-400/80" />
                <span>
                  QuantumMed AI &copy; 2026 &bull; Hybrid Quantum-Classical Medical Intelligence
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-4 font-mono text-[11px]">
                <Link to="/predict" className="hover:text-cyan-400 transition">Prediction Studio</Link>
                <Link to="/body-explorer" className="hover:text-emerald-400 transition">Body Explorer</Link>
                <Link to="/benchmarking" className="hover:text-cyan-400 transition">Benchmarks</Link>
                <Link to="/quantum" className="hover:text-purple-400 transition">Quantum Research</Link>
              </div>
            </div>
          </footer>
        </div>
      </BrowserRouter>
    </AuthProvider>
  );
}
