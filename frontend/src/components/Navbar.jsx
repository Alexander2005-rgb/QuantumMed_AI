import React, { useState, useEffect, useRef, useMemo } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import api from '../api/client';
import UnifiedReportUploadModal from './UnifiedReportUploadModal';
import {
  Activity,
  Cpu,
  BarChart3,
  Search,
  History,
  LogOut,
  User,
  Atom,
  FlaskConical,
  Shield,
  Heart,
  Brain,
  ChevronDown,
  Menu,
  X,
  Command,
  RefreshCw,
  ArrowRight,
  Sparkles,
  Eye,
  UploadCloud,
} from 'lucide-react';

export default function Navbar() {
  const { user, logout, isAuthenticated } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  const [dbConnected, setDbConnected] = useState(null);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [openDropdown, setOpenDropdown] = useState(null); // 'predict' | 'explain' | 'research' | 'user' | 'status' | null
  const [mobileOpen, setMobileOpen] = useState(false);
  const [cmdOpen, setCmdOpen] = useState(false);
  const [cmdQuery, setCmdQuery] = useState('');
  const [cmdIndex, setCmdIndex] = useState(0);
  const [unifiedUploadOpen, setUnifiedUploadOpen] = useState(false);

  const navRef = useRef(null);
  const cmdInputRef = useRef(null);

  const isResearcherOrAdmin = user?.role === 'researcher' || user?.role === 'admin';
  const isAdmin = user?.role === 'admin';

  const checkHealth = () => {
    setCheckingHealth(true);
    api
      .get('/health')
      .then((res) => {
        setDbConnected(res.data?.database?.connected ?? false);
      })
      .catch(() => {
        setDbConnected(false);
      })
      .finally(() => {
        setCheckingHealth(false);
      });
  };

  useEffect(() => {
    checkHealth();
  }, []);

  // Close dropdowns & mobile menu on route change
  useEffect(() => {
    setOpenDropdown(null);
    setMobileOpen(false);
    setCmdOpen(false);
  }, [location.pathname]);

  // Close dropdowns on outside click or Escape; Ctrl+K / Cmd+K opens quick switcher
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (navRef.current && !navRef.current.contains(e.target)) {
        setOpenDropdown(null);
      }
    };
    const handleKeyDown = (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCmdOpen((prev) => !prev);
        setCmdQuery('');
      } else if (e.key === 'Escape') {
        setOpenDropdown(null);
        setMobileOpen(false);
        setCmdOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, []);

  useEffect(() => {
    if (cmdOpen) {
      setTimeout(() => cmdInputRef.current?.focus(), 30);
    }
  }, [cmdOpen]);

  const predictItems = [
    {
      name: 'Breast Cancer (WDBC)',
      desc: '30 nuclear morphometry features + PDF/MRI upload',
      path: '/predict',
      icon: Cpu,
      color: 'text-cyan-400',
    },
    {
      name: 'Cardiovascular Disease',
      desc: '11 clinical biomarkers • Hybrid QNN deployed',
      path: '/cardiovascular/predict',
      icon: Heart,
      color: 'text-rose-400',
      badge: 'HYBRID',
    },
    {
      name: "Alzheimer's Disease",
      desc: 'Full (32) & Reduced (22) screening configurations',
      path: '/alzheimers/predict',
      icon: Brain,
      color: 'text-purple-400',
      badge: 'NEW',
    },
  ];

  const explainItems = [
    {
      name: 'Breast Cancer SHAP',
      desc: 'Local & global WDBC morphometric attributions',
      path: '/explainability',
      icon: Search,
      color: 'text-cyan-400',
    },
    {
      name: 'Cardiovascular SHAP',
      desc: 'Permutation & Kernel SHAP with additivity check',
      path: '/cardiovascular/explainability',
      icon: Heart,
      color: 'text-rose-400',
    },
    {
      name: "Alzheimer's SHAP",
      desc: 'Dual-configuration SHAP waterfall & global rank',
      path: '/alzheimers/explainability',
      icon: Brain,
      color: 'text-purple-400',
    },
  ];

  const researchItems = [
    {
      name: 'Model Comparison',
      desc: 'Compare classical, hybrid & quantum models',
      path: '/comparison',
      icon: BarChart3,
      color: 'text-cyan-400',
    },
    {
      name: 'Quantum Research',
      desc: '4-qubit circuits, ansatz & 5-seed studies',
      path: '/quantum',
      icon: Atom,
      color: 'text-purple-400',
      badge: 'QML',
    },
    {
      name: 'Benchmarking',
      desc: 'Bootstrap CIs, ROC-AUC & calibration curves',
      path: '/benchmarking',
      icon: FlaskConical,
      color: 'text-emerald-400',
    },
    ...(isResearcherOrAdmin
      ? [
          {
            name: 'Research Workspace',
            desc: 'Paired statistics & raw evaluation runs',
            path: '/research',
            icon: Sparkles,
            color: 'text-amber-400',
            badge: 'PRO',
          },
        ]
      : []),
  ];

  const allSearchableRoutes = useMemo(
    () => [
      { name: 'Platform Dashboard', desc: 'Overview & disease catalog', path: '/', icon: Activity, group: 'General' },
      { name: 'Live Body Explorer', desc: 'Interactive human body & organ details', path: '/body-explorer', icon: Eye, group: 'General' },
      ...predictItems.map((i) => ({ ...i, group: 'Prediction Studios' })),
      ...explainItems.map((i) => ({ ...i, group: 'Explainability (SHAP)' })),
      ...researchItems.map((i) => ({ ...i, group: 'Research & Benchmarking' })),
      { name: 'History & Reports', desc: 'Saved predictions & clinical reports', path: '/history', icon: History, group: 'General' },
      ...(isAdmin
        ? [{ name: 'Admin Console', desc: 'Users, models & audit logs', path: '/admin', icon: Shield, group: 'Admin' }]
        : []),
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [isResearcherOrAdmin, isAdmin]
  );

  const filteredRoutes = useMemo(() => {
    const q = cmdQuery.trim().toLowerCase();
    if (!q) return allSearchableRoutes;
    return allSearchableRoutes.filter(
      (r) =>
        r.name.toLowerCase().includes(q) ||
        r.desc.toLowerCase().includes(q) ||
        r.group.toLowerCase().includes(q)
    );
  }, [cmdQuery, allSearchableRoutes]);

  const isGroupActive = (items) => items.some((i) => location.pathname.startsWith(i.path));
  const isActive = (path) => (path === '/' ? location.pathname === '/' : location.pathname.startsWith(path));

  const toggleDropdown = (key) => {
    setOpenDropdown((prev) => (prev === key ? null : key));
  };

  const renderDropdownMenu = (key, label, Icon, items, accentClass = 'text-cyan-400', wideLabel = null) => {
    const active = isGroupActive(items);
    const open = openDropdown === key;
    return (
      <div className="relative">
        <button
          type="button"
          onClick={() => toggleDropdown(key)}
          className={`flex items-center gap-1.5 px-2.5 2xl:px-3 py-1.5 rounded-xl text-[13px] 2xl:text-sm font-medium whitespace-nowrap transition-all ${
            active || open
              ? 'bg-white/[0.08] text-white border border-white/15 shadow-sm shadow-black/20'
              : 'text-slate-300 hover:text-white hover:bg-white/[0.05] border border-transparent'
          }`}
        >
          <Icon className={`w-4 h-4 shrink-0 ${active || open ? accentClass : 'text-slate-400'}`} />
          {wideLabel ? (
            <>
              <span className="2xl:hidden">{label}</span>
              <span className="hidden 2xl:inline">{wideLabel}</span>
            </>
          ) : (
            <span>{label}</span>
          )}
          <ChevronDown
            className={`w-3.5 h-3.5 text-slate-400 transition-transform duration-200 ${
              open ? 'rotate-180 text-white' : ''
            }`}
          />
        </button>

        {open && (
          <div className="absolute left-0 mt-2.5 w-80 rounded-2xl bg-slate-900/95 backdrop-blur-2xl border border-white/10 shadow-2xl shadow-black/60 p-2 z-50 animate-fade-up">
            {items.map((item) => {
              const ItemIcon = item.icon;
              const itemActive = isActive(item.path);
              return (
                <Link
                  key={item.path}
                  to={item.path}
                  onClick={() => setOpenDropdown(null)}
                  className={`flex items-start gap-3 p-2.5 rounded-xl transition group ${
                    itemActive
                      ? 'bg-slate-800/90 border border-slate-700'
                      : 'hover:bg-slate-800/60 border border-transparent'
                  }`}
                >
                  <div className="p-2 rounded-lg bg-slate-950 border border-slate-800 group-hover:border-slate-700 shrink-0">
                    <ItemIcon className={`w-4 h-4 ${item.color || 'text-cyan-400'}`} />
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-slate-100 group-hover:text-white truncate">
                        {item.name}
                      </span>
                      {item.badge && (
                        <span
                          className={`px-1.5 py-0.2 rounded text-[9px] font-mono font-bold border ${
                            item.badge === 'HYBRID'
                              ? 'bg-rose-950 text-rose-300 border-rose-800'
                              : item.badge === 'NEW'
                              ? 'bg-purple-950 text-purple-300 border-purple-800'
                              : 'bg-amber-950 text-amber-300 border-amber-800'
                          }`}
                        >
                          {item.badge}
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-slate-400 mt-0.5 line-clamp-1">{item.desc}</p>
                  </div>
                </Link>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      <nav
        ref={navRef}
        className="bg-slate-950/80 backdrop-blur-xl border-b border-white/[0.08] shadow-lg shadow-black/25 sticky top-0 z-50"
      >
        <div className="absolute inset-x-0 bottom-0 h-[1px] bg-gradient-to-r from-transparent via-cyan-500/35 to-transparent pointer-events-none" />
        <div className="max-w-[1400px] mx-auto px-3 sm:px-5 lg:px-6">
          <div className="flex items-center justify-between h-16 gap-2">
            {/* Logo */}
            <Link to="/" className="flex items-center gap-2.5 group shrink-0">
              <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-cyan-600 via-teal-500 to-indigo-600 p-0.5 shadow-lg shadow-cyan-500/20 group-hover:shadow-cyan-500/40 group-hover:scale-105 transition">
                <div className="w-full h-full bg-slate-950 rounded-[10px] flex items-center justify-center">
                  <Atom className="w-5 h-5 text-cyan-400 animate-spin-slow" />
                </div>
              </div>
              <div className="hidden sm:block">
                <div className="flex items-center gap-1.5">
                  <span className="font-extrabold text-base xl:text-lg tracking-tight bg-gradient-to-r from-white via-slate-100 to-cyan-300 bg-clip-text text-transparent">
                    QuantumMed
                  </span>
                  <span className="text-[11px] px-1.5 py-0.5 rounded font-mono font-bold bg-cyan-950 text-cyan-400 border border-cyan-800">
                    AI
                  </span>
                </div>
                <p className="hidden 2xl:block text-[10px] font-mono text-slate-400 uppercase tracking-widest -mt-0.5">
                  Hybrid Quantum-Classical
                </p>
              </div>
            </Link>

            {/* Desktop Grouped Navigation */}
            <div className="hidden xl:flex items-center gap-1 shrink-0">
              <Link
                to="/"
                className={`flex items-center gap-1.5 px-2.5 2xl:px-3 py-1.5 rounded-xl text-[13px] 2xl:text-sm font-medium whitespace-nowrap transition-all ${
                  isActive('/')
                    ? 'bg-cyan-500/12 text-cyan-300 border border-cyan-500/30 shadow-sm shadow-cyan-500/10'
                    : 'text-slate-300 hover:text-white hover:bg-white/[0.05] border border-transparent'
                }`}
              >
                <Activity className={`w-4 h-4 shrink-0 ${isActive('/') ? 'text-cyan-400' : 'text-slate-400'}`} />
                <span>Dashboard</span>
              </Link>

              {renderDropdownMenu('predict', 'Predict', Cpu, predictItems, 'text-cyan-400')}
              {renderDropdownMenu('explain', 'SHAP', Search, explainItems, 'text-purple-400', 'Explainability')}
              {renderDropdownMenu('research', 'Research', FlaskConical, researchItems, 'text-emerald-400')}

              <Link
                to="/body-explorer"
                className={`flex items-center gap-1.5 px-2.5 2xl:px-3 py-1.5 rounded-xl text-[13px] 2xl:text-sm font-medium whitespace-nowrap transition-all ${
                  isActive('/body-explorer')
                    ? 'bg-emerald-500/12 text-emerald-300 border border-emerald-500/30 shadow-sm shadow-emerald-500/10'
                    : 'text-slate-300 hover:text-white hover:bg-white/[0.05] border border-transparent'
                }`}
              >
                <Eye className={`w-4 h-4 shrink-0 ${isActive('/body-explorer') ? 'text-emerald-400' : 'text-emerald-400/80'}`} />
                <span>Body Explorer</span>
              </Link>

              <Link
                to="/history"
                className={`flex items-center gap-1.5 px-2.5 2xl:px-3 py-1.5 rounded-xl text-[13px] 2xl:text-sm font-medium whitespace-nowrap transition-all ${
                  isActive('/history')
                    ? 'bg-cyan-500/12 text-cyan-300 border border-cyan-500/30 shadow-sm shadow-cyan-500/10'
                    : 'text-slate-300 hover:text-white hover:bg-white/[0.05] border border-transparent'
                }`}
              >
                <History className={`w-4 h-4 shrink-0 ${isActive('/history') ? 'text-cyan-400' : 'text-slate-400'}`} />
                <span>History</span>
              </Link>

              {isAdmin && (
                <Link
                  to="/admin"
                  className={`flex items-center gap-1.5 px-2.5 2xl:px-3 py-1.5 rounded-xl text-[13px] 2xl:text-sm font-medium whitespace-nowrap transition-all ${
                    isActive('/admin')
                      ? 'bg-rose-950/80 text-rose-300 border border-rose-700/60 shadow-sm'
                      : 'text-slate-300 hover:text-white hover:bg-white/[0.05] border border-transparent'
                  }`}
                >
                  <Shield className={`w-4 h-4 shrink-0 ${isActive('/admin') ? 'text-rose-400' : 'text-slate-400'}`} />
                  <span>Admin</span>
                </Link>
              )}
            </div>

            {/* Right Controls: Quick Upload, Quick Jump (Ctrl+K), Health Pill, User Menu, Mobile Toggle */}
            <div className="flex items-center gap-1.5 xl:gap-2 shrink-0">
              {/* Single-Step Multi-Disease Report Upload */}
              <button
                type="button"
                onClick={() => setUnifiedUploadOpen(true)}
                className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-gradient-to-r from-purple-600/25 to-indigo-600/25 hover:from-purple-600/40 hover:to-indigo-600/40 border border-purple-400/40 text-xs font-mono font-bold text-purple-200 shadow-sm shadow-purple-500/10 transition whitespace-nowrap"
                title="Upload PDF / Report once for all 3 models"
              >
                <UploadCloud className="w-3.5 h-3.5 text-purple-300 shrink-0" />
                <span className="hidden 2xl:inline">Upload Report</span>
              </button>

              {/* Quick Jump Search Trigger */}
              <button
                type="button"
                onClick={() => {
                  setCmdOpen(true);
                  setCmdQuery('');
                }}
                className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-slate-950/80 hover:bg-slate-800 border border-slate-800 hover:border-slate-700 text-xs text-slate-400 hover:text-slate-200 transition whitespace-nowrap"
                title="Quick Jump (Ctrl+K)"
              >
                <Search className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                <span className="hidden 2xl:inline">Quick Jump</span>
                <kbd className="hidden xl:inline-flex items-center gap-0.5 px-1.5 py-0.5 text-[10px] font-mono bg-slate-900 border border-slate-700 rounded text-slate-400">
                  <Command className="w-2.5 h-2.5" />K
                </kbd>
              </button>

              {/* Interactive System Status Pill */}
              {dbConnected !== null && (
                <div className="relative hidden xl:block">
                  <button
                    type="button"
                    onClick={() => toggleDropdown('status')}
                    className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-[11px] font-mono border transition hover:brightness-110 whitespace-nowrap ${
                      dbConnected
                        ? 'bg-emerald-950/80 text-emerald-300 border-emerald-800'
                        : 'bg-amber-950/80 text-amber-300 border-amber-800'
                    }`}
                  >
                    <span
                      className={`w-1.5 h-1.5 rounded-full ${
                        dbConnected ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                      }`}
                    />
                    <span>{dbConnected ? 'Atlas Live' : 'In-Memory'}</span>
                  </button>

                  {openDropdown === 'status' && (
                    <div className="absolute right-0 mt-2.5 w-64 rounded-2xl bg-slate-900/95 backdrop-blur-2xl border border-white/10 shadow-2xl shadow-black/60 p-3.5 z-50 space-y-2.5 text-xs animate-fade-up">
                      <div className="flex items-center justify-between">
                        <span className="font-bold text-white">Platform Telemetry</span>
                        <button
                          type="button"
                          onClick={checkHealth}
                          className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-cyan-400 transition"
                          title="Refresh status"
                        >
                          <RefreshCw className={`w-3.5 h-3.5 ${checkingHealth ? 'animate-spin' : ''}`} />
                        </button>
                      </div>
                      <div className="p-2.5 rounded-xl bg-slate-950 border border-slate-800 space-y-1 font-mono text-[11px]">
                        <div className="flex justify-between">
                          <span className="text-slate-400">MongoDB Atlas:</span>
                          <span className={dbConnected ? 'text-emerald-400' : 'text-amber-400'}>
                            {dbConnected ? 'Connected' : 'Offline'}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-slate-400">Node Gateway:</span>
                          <span className="text-emerald-400">Online (:5000)</span>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* User Menu / Auth */}
              {isAuthenticated ? (
                <div className="relative">
                  <button
                    type="button"
                    onClick={() => toggleDropdown('user')}
                    className="flex items-center gap-2 px-2.5 py-1.5 rounded-xl bg-slate-800/70 hover:bg-slate-800 border border-slate-700/80 transition"
                  >
                    <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-cyan-500 to-indigo-600 flex items-center justify-center text-slate-950 font-bold text-xs">
                      {(user?.name || 'U').charAt(0).toUpperCase()}
                    </div>
                    <div className="hidden 2xl:block text-left">
                      <div className="text-xs font-semibold text-slate-100 leading-tight max-w-[85px] truncate">
                        {user?.name}
                      </div>
                      <div className="text-[10px] font-mono text-cyan-400 capitalize leading-tight">
                        {user?.role}
                      </div>
                    </div>
                    <ChevronDown
                      className={`w-3.5 h-3.5 text-slate-400 transition-transform ${
                        openDropdown === 'user' ? 'rotate-180 text-white' : ''
                      }`}
                    />
                  </button>

                  {openDropdown === 'user' && (
                    <div className="absolute right-0 mt-2.5 w-56 rounded-2xl bg-slate-900/95 backdrop-blur-2xl border border-white/10 shadow-2xl shadow-black/60 p-2 z-50 space-y-1 animate-fade-up">
                      <div className="px-3 py-2 border-b border-slate-800">
                        <div className="text-xs font-bold text-white truncate">{user?.name}</div>
                        <div className="text-[11px] font-mono text-slate-400 truncate">{user?.email}</div>
                      </div>
                      <Link
                        to="/history"
                        onClick={() => setOpenDropdown(null)}
                        className="flex items-center gap-2 px-3 py-2 rounded-xl text-xs text-slate-300 hover:text-white hover:bg-slate-800 transition"
                      >
                        <History className="w-3.5 h-3.5 text-cyan-400" />
                        Prediction History
                      </Link>
                      <button
                        type="button"
                        onClick={logout}
                        className="w-full flex items-center gap-2 px-3 py-2 rounded-xl text-xs text-rose-400 hover:bg-rose-950/60 transition"
                      >
                        <LogOut className="w-3.5 h-3.5" />
                        Sign Out
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <div className="flex items-center gap-1.5">
                  <Link
                    to="/login"
                    className="px-2.5 py-1.5 rounded-xl text-xs font-semibold text-slate-200 hover:text-white hover:bg-slate-800 transition whitespace-nowrap"
                  >
                    Sign In
                  </Link>
                  <Link
                    to="/register"
                    className="px-2.5 py-1.5 rounded-xl text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold shadow-md shadow-cyan-500/20 transition whitespace-nowrap"
                  >
                    Register
                  </Link>
                </div>
              )}

              {/* Mobile Hamburger */}
              <button
                type="button"
                onClick={() => setMobileOpen((prev) => !prev)}
                className="xl:hidden p-2 rounded-xl bg-white/[0.05] text-slate-300 hover:text-white border border-white/10 transition"
                aria-label="Toggle navigation menu"
              >
                {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
              </button>
            </div>
          </div>
        </div>

        {/* Mobile Drawer */}
        {mobileOpen && (
          <div className="xl:hidden border-t border-white/[0.07] bg-slate-950/95 backdrop-blur-xl px-4 py-4 space-y-4 max-h-[82vh] overflow-y-auto animate-fade-up">
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => {
                  setMobileOpen(false);
                  setUnifiedUploadOpen(true);
                }}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-purple-600/25 border border-purple-400/40 text-xs font-mono font-bold text-purple-200"
              >
                <UploadCloud className="w-3.5 h-3.5 text-purple-300" />
                Upload Report
              </button>
              <button
                type="button"
                onClick={() => {
                  setMobileOpen(false);
                  setCmdOpen(true);
                  setCmdQuery('');
                }}
                className="flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl bg-white/[0.05] border border-white/10 text-xs font-mono text-slate-300"
              >
                <Search className="w-3.5 h-3.5 text-cyan-400" />
                Quick Jump
              </button>
            </div>
            <Link
              to="/"
              className="flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm font-semibold text-slate-200 hover:bg-slate-800"
            >
              <Activity className="w-4 h-4 text-cyan-400" />
              Dashboard
            </Link>
            <Link
              to="/body-explorer"
              className="flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm font-semibold text-slate-200 hover:bg-slate-800"
            >
              <Eye className="w-4 h-4 text-emerald-400" />
              Live Body Explorer
            </Link>

            <div className="space-y-1">
              <div className="px-3 text-[10px] font-mono uppercase tracking-wider text-slate-500">
                Prediction Studios
              </div>
              {predictItems.map((item) => {
                const Icon = item.icon;
                return (
                  <Link
                    key={item.path}
                    to={item.path}
                    className="flex items-center justify-between px-3 py-2 rounded-xl text-sm text-slate-300 hover:bg-slate-800"
                  >
                    <span className="flex items-center gap-2.5">
                      <Icon className={`w-4 h-4 ${item.color}`} />
                      {item.name}
                    </span>
                    {item.badge && (
                      <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                        {item.badge}
                      </span>
                    )}
                  </Link>
                );
              })}
            </div>

            <div className="space-y-1">
              <div className="px-3 text-[10px] font-mono uppercase tracking-wider text-slate-500">
                Explainability (SHAP)
              </div>
              {explainItems.map((item) => {
                const Icon = item.icon;
                return (
                  <Link
                    key={item.path}
                    to={item.path}
                    className="flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm text-slate-300 hover:bg-slate-800"
                  >
                    <Icon className={`w-4 h-4 ${item.color}`} />
                    {item.name}
                  </Link>
                );
              })}
            </div>

            <div className="space-y-1">
              <div className="px-3 text-[10px] font-mono uppercase tracking-wider text-slate-500">
                Research &amp; Governance
              </div>
              {researchItems.map((item) => {
                const Icon = item.icon;
                return (
                  <Link
                    key={item.path}
                    to={item.path}
                    className="flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm text-slate-300 hover:bg-slate-800"
                  >
                    <Icon className={`w-4 h-4 ${item.color}`} />
                    {item.name}
                  </Link>
                );
              })}
              <Link
                to="/history"
                className="flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm text-slate-300 hover:bg-slate-800"
              >
                <History className="w-4 h-4 text-cyan-400" />
                History &amp; Reports
              </Link>
              {isAdmin && (
                <Link
                  to="/admin"
                  className="flex items-center gap-2.5 px-3 py-2 rounded-xl text-sm text-rose-300 hover:bg-rose-950/50"
                >
                  <Shield className="w-4 h-4 text-rose-400" />
                  Admin Console
                </Link>
              )}
            </div>
          </div>
        )}
      </nav>

      {/* Quick Jump Command Palette (Ctrl+K) */}
      {cmdOpen && (
        <div
          className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-md flex items-start justify-center pt-20 px-4"
          onClick={() => setCmdOpen(false)}
        >
          <div
            className="w-full max-w-lg rounded-2xl bg-slate-900/95 border border-white/10 shadow-2xl shadow-black/70 overflow-hidden animate-fade-up"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-3 px-4 py-3.5 border-b border-white/[0.07]">
              <Search className="w-4 h-4 text-cyan-400" />
              <input
                ref={cmdInputRef}
                type="text"
                value={cmdQuery}
                onChange={(e) => {
                  setCmdQuery(e.target.value);
                  setCmdIndex(0);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    setCmdIndex((prev) => (filteredRoutes.length ? (prev + 1) % filteredRoutes.length : 0));
                  } else if (e.key === 'ArrowUp') {
                    e.preventDefault();
                    setCmdIndex((prev) =>
                      filteredRoutes.length ? (prev - 1 + filteredRoutes.length) % filteredRoutes.length : 0
                    );
                  } else if (e.key === 'Enter' && filteredRoutes.length > 0) {
                    const target = filteredRoutes[cmdIndex] || filteredRoutes[0];
                    navigate(target.path);
                    setCmdOpen(false);
                  }
                }}
                placeholder="Jump to studio, SHAP explainer, or benchmark..."
                className="w-full bg-transparent text-sm text-white placeholder-slate-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setCmdOpen(false)}
                className="text-[11px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 hover:text-white"
              >
                ESC
              </button>
            </div>
            <div className="max-h-80 overflow-y-auto p-2 space-y-1">
              {filteredRoutes.length === 0 ? (
                <div className="py-8 text-center text-xs text-slate-500 font-mono">
                  No matching routes found.
                </div>
              ) : (
                filteredRoutes.map((r, idx) => {
                  const Icon = r.icon;
                  const isHighlighted = idx === cmdIndex;
                  return (
                    <button
                      key={r.path}
                      type="button"
                      onMouseEnter={() => setCmdIndex(idx)}
                      onClick={() => {
                        navigate(r.path);
                        setCmdOpen(false);
                      }}
                      className={`w-full flex items-center justify-between p-2.5 rounded-xl text-left transition group ${
                        isHighlighted ? 'bg-cyan-500/15 border border-cyan-500/30' : 'hover:bg-slate-800/80 border border-transparent'
                      }`}
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <Icon className={`w-4 h-4 shrink-0 ${r.color || 'text-cyan-400'}`} />
                        <div className="min-w-0">
                          <div className="text-xs font-bold text-slate-100 truncate">{r.name}</div>
                          <div className="text-[11px] text-slate-400 truncate">
                            {r.group} &bull; {r.desc}
                          </div>
                        </div>
                      </div>
                      <ArrowRight className={`w-3.5 h-3.5 shrink-0 transition ${isHighlighted ? 'text-cyan-400 translate-x-0.5' : 'text-slate-500 group-hover:text-cyan-400'}`} />
                    </button>
                  );
                })
              )}
            </div>
            <div className="px-4 py-2 border-t border-white/[0.06] bg-slate-950/60 flex items-center justify-between text-[10px] font-mono text-slate-500">
              <span>↑↓ Navigate &bull; ↵ Open</span>
              <span>ESC Close</span>
            </div>
          </div>
        </div>
      )}
      <UnifiedReportUploadModal
        isOpen={unifiedUploadOpen}
        onClose={() => setUnifiedUploadOpen(false)}
      />
    </>
  );
}
