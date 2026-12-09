import React, { useState, useEffect, useMemo } from 'react';
import { Link } from 'react-router-dom';
import api from '../api/client';
import { useAuth } from '../context/AuthContext';
import {
  Brain,
  Activity,
  Cpu,
  ArrowRight,
  ShieldAlert,
  Sparkles,
  CheckCircle2,
  Clock,
  Info,
  Layers,
  Eye,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Scan,
  User,
} from 'lucide-react';
import { formatPct } from '../utils/formatters';

const BASE_ORGANS = [
  {
    id: 'brain',
    name: 'Brain & Central Nervous System',
    shortName: 'Brain',
    system: 'Nervous',
    genders: ['male', 'female'],
    diseaseSlug: 'alzheimers',
    studioPath: '/alzheimers/predict',
    explainPath: '/alzheimers/explainability',
    moduleStatus: 'ACTIVE • HYBRID QNN',
    accent: '#a855f7',
    badgeClass: 'bg-purple-950 text-purple-300 border-purple-800',
    callout: { x: 160, y: 52, lx: 255, ly: 42 },
    summary:
      'Controls cognition, memory consolidation, executive function, and activities of daily living. Primary organ evaluated by the QuantumMed Alzheimer’s Disease module.',
    vitalLabel: 'Neural Activity Index',
    vitalValue: 'MMSE 29 / 30 (Ref)',
    biomarkers: [
      { label: 'MMSE Score', value: '0 – 30 scale' },
      { label: 'Functional Assessment', value: '0 – 10 scale' },
      { label: 'ADL (Daily Living)', value: '0 – 10 scale' },
      { label: 'Systolic / Diastolic BP', value: 'Vascular perfusion' },
    ],
    functions: [
      'Memory encoding & hippocampal retrieval',
      'Executive planning, orientation & language',
      'Autonomic regulation of heart rate and respiration',
    ],
  },
  {
    id: 'heart',
    name: 'Heart & Cardiovascular System',
    shortName: 'Heart',
    system: 'Cardiovascular',
    genders: ['male', 'female'],
    diseaseSlug: 'cardiovascular',
    studioPath: '/cardiovascular/predict',
    explainPath: '/cardiovascular/explainability',
    moduleStatus: 'ACTIVE • HYBRID QNN',
    accent: '#f43f5e',
    badgeClass: 'bg-rose-950 text-rose-300 border-rose-800',
    callout: { x: 164, y: 168, lx: 262, ly: 158 },
    summary:
      'Pumps oxygenated blood through systemic and pulmonary circulation. Evaluated across 11 personal, clinical, and lifestyle biomarkers using PennyLane Hybrid QNN.',
    vitalLabel: 'Live Resting Rhythm',
    vitalValue: '72 BPM • 118/76 mmHg',
    biomarkers: [
      { label: 'Systolic BP (ap_hi)', value: '90 – 120 mmHg (Ref)' },
      { label: 'Diastolic BP (ap_lo)', value: '60 – 80 mmHg (Ref)' },
      { label: 'Cholesterol Tier', value: '1 (Normal) – 3 (High)' },
      { label: 'Glucose Tier', value: '1 (Normal) – 3 (High)' },
    ],
    functions: [
      'Systemic arterial perfusion & oxygen delivery',
      'Coronary circulation & pressure regulation',
      'Metabolic lipid and glucose transport',
    ],
  },
  {
    id: 'lungs',
    name: 'Lungs & Respiratory System',
    shortName: 'Lungs',
    system: 'Respiratory',
    genders: ['male', 'female'],
    diseaseSlug: null,
    studioPath: null,
    explainPath: null,
    moduleStatus: 'ANATOMY REFERENCE',
    accent: '#38bdf8',
    badgeClass: 'bg-sky-950 text-sky-300 border-sky-800',
    callout: { x: 126, y: 164, lx: 46, ly: 130 },
    summary:
      'Facilitates alveolar gas exchange, oxygenating hemoglobin and clearing carbon dioxide. Closely coupled with cardiovascular and systemic metabolic health.',
    vitalLabel: 'Respiratory Telemetry',
    vitalValue: '16 Breaths/min • SpO2 98%',
    biomarkers: [
      { label: 'SpO2 Saturation', value: '95% – 100% (Ref)' },
      { label: 'FEV1 / FVC Ratio', value: '0.75 – 0.85' },
      { label: 'Smoking Exposure', value: 'Tracked in Cardio & AD' },
      { label: 'Aerobic Activity', value: 'hrs/week' },
    ],
    functions: [
      'Alveolar O2 / CO2 gas exchange',
      'Acid-base blood pH buffering',
      'Pulmonary vascular filtration',
    ],
  },
  {
    id: 'breast',
    name: 'Breast & Thoracic Lymphatics',
    shortName: 'Breast Tissue',
    system: 'Lymphatic / Oncology',
    genders: ['female', 'male'],
    diseaseSlug: 'breast-cancer-wdbc',
    studioPath: '/predict',
    explainPath: '/explainability',
    moduleStatus: 'ACTIVE • WDBC',
    accent: '#06b6d4',
    badgeClass: 'bg-cyan-950 text-cyan-300 border-cyan-800',
    callout: { x: 188, y: 178, lx: 266, ly: 196 },
    summary:
      'Evaluated in QuantumMed AI via 30 fine-needle aspirate (FNA) nuclear morphometry measurements (radius, texture, perimeter, area, concavity, symmetry). Primarily screened in women, with male thoracic tissue also supported.',
    vitalLabel: 'Morphometry Protocol',
    vitalValue: '30 WDBC Features',
    biomarkers: [
      { label: 'Mean Radius', value: '6.98 – 28.11 mm' },
      { label: 'Mean Perimeter', value: '43.79 – 188.5 mm' },
      { label: 'Mean Area', value: '143.5 – 2501 mm²' },
      { label: 'Concave Points', value: 'Nuclear contour index' },
    ],
    functions: [
      'Glandular epithelial tissue structure',
      'Axillary & thoracic lymphatic drainage',
      'Cellular nuclear morphology screening',
    ],
  },
  {
    id: 'liver',
    name: 'Liver (Hepatic System)',
    shortName: 'Liver',
    system: 'Metabolic',
    genders: ['male', 'female'],
    diseaseSlug: null,
    studioPath: null,
    explainPath: null,
    moduleStatus: 'ANATOMY REFERENCE',
    accent: '#f59e0b',
    badgeClass: 'bg-amber-950 text-amber-300 border-amber-800',
    callout: { x: 136, y: 228, lx: 44, ly: 222 },
    summary:
      'Primary metabolic organ responsible for cholesterol synthesis, lipid clearance, detoxification, and glycogen storage. Lipid biomarkers directly feed Cardiovascular and Alzheimer’s models.',
    vitalLabel: 'Metabolic Status',
    vitalValue: 'Total Chol < 200 mg/dL',
    biomarkers: [
      { label: 'Total Cholesterol', value: '< 200 mg/dL (Ref)' },
      { label: 'LDL / HDL Ratio', value: 'Lipid balance' },
      { label: 'Triglycerides', value: '< 150 mg/dL (Ref)' },
      { label: 'Alcohol Intake', value: 'units/week' },
    ],
    functions: [
      'Endogenous cholesterol & lipoprotein synthesis',
      'Glycogenolysis & fasting glucose homeostasis',
      'Xenobiotic & metabolic detoxification',
    ],
  },
  {
    id: 'stomach',
    name: 'Stomach & Pancreas (Endocrine)',
    shortName: 'Stomach & Pancreas',
    system: 'Metabolic',
    genders: ['male', 'female'],
    diseaseSlug: null,
    studioPath: null,
    explainPath: null,
    moduleStatus: 'ROADMAP • DIABETES',
    accent: '#10b981',
    badgeClass: 'bg-emerald-950 text-emerald-300 border-emerald-800',
    callout: { x: 178, y: 240, lx: 264, ly: 244 },
    summary:
      'Coordinates nutrient digestion and pancreatic insulin/glucagon secretion to regulate systemic blood glucose levels.',
    vitalLabel: 'Glycemic Index',
    vitalValue: 'Fasting < 100 mg/dL',
    biomarkers: [
      { label: 'Fasting Glucose', value: '70 – 99 mg/dL (Ref)' },
      { label: 'BMI', value: '18.5 – 24.9 kg/m²' },
      { label: 'Diet Quality', value: '0 – 10 score' },
      { label: 'Diabetes Flag', value: 'Tracked in AD & Cardio' },
    ],
    functions: [
      'Macronutrient enzymatic digestion',
      'Beta-cell insulin & glycemic regulation',
      'Incretin & metabolic hormone signaling',
    ],
  },
  {
    id: 'kidneys',
    name: 'Kidneys (Renal System)',
    shortName: 'Kidneys',
    system: 'Renal',
    genders: ['male', 'female'],
    diseaseSlug: null,
    studioPath: null,
    explainPath: null,
    moduleStatus: 'ANATOMY REFERENCE',
    accent: '#ec4899',
    badgeClass: 'bg-pink-950 text-pink-300 border-pink-800',
    callout: { x: 134, y: 274, lx: 46, ly: 278 },
    summary:
      'Regulates fluid balance, electrolyte homeostasis, and arterial blood pressure via the renin-angiotensin system.',
    vitalLabel: 'Vascular Filtration',
    vitalValue: 'eGFR > 90 mL/min (Ref)',
    biomarkers: [
      { label: 'Hypertension Flag', value: 'Tracked in AD & Cardio' },
      { label: 'Systolic / Diastolic BP', value: 'Renal perfusion link' },
      { label: 'Fluid & Electrolyte', value: 'Na+ / K+ balance' },
      { label: 'Metabolic Clearance', value: 'Creatinine / Urea' },
    ],
    functions: [
      'Glomerular filtration & waste excretion',
      'Renin-angiotensin blood pressure control',
      'Erythropoietin & vitamin D activation',
    ],
  },
  {
    id: 'pelvic_female',
    name: 'Uterus & Ovaries (Female Reproductive)',
    shortName: 'Reproductive (Women)',
    system: 'Reproductive',
    genders: ['female'],
    diseaseSlug: null,
    studioPath: null,
    explainPath: null,
    moduleStatus: 'WOMEN ANATOMY',
    accent: '#f472b6',
    badgeClass: 'bg-pink-950 text-pink-300 border-pink-800',
    callout: { x: 160, y: 318, lx: 262, ly: 320 },
    summary:
      'Endocrine and reproductive system regulating estrogen/progesterone cycles, bone density preservation, and cardiometabolic protective signaling.',
    vitalLabel: 'Endocrine Profile',
    vitalValue: 'Hormonal Balance',
    biomarkers: [
      { label: 'Estrogen / Progesterone', value: 'Endocrine axis' },
      { label: 'FSH / LH Ratio', value: 'Pituitary feedback' },
      { label: 'Pelvic Ultrasound', value: 'Structural reference' },
      { label: 'Hemoglobin / Iron', value: 'Hematologic status' },
    ],
    functions: [
      'Endocrine estrogen & progesterone synthesis',
      'Cardioprotective & neuroprotective hormone signaling',
      'Reproductive physiology & pelvic support',
    ],
  },
  {
    id: 'pelvic_male',
    name: 'Prostate & Male Pelvic System',
    shortName: 'Prostate (Men)',
    system: 'Reproductive',
    genders: ['male'],
    diseaseSlug: null,
    studioPath: null,
    explainPath: null,
    moduleStatus: 'MEN ANATOMY',
    accent: '#60a5fa',
    badgeClass: 'bg-blue-950 text-blue-300 border-blue-800',
    callout: { x: 160, y: 320, lx: 262, ly: 320 },
    summary:
      'Male pelvic exocrine gland situated below the bladder, evaluated alongside age, cardiovascular health, and urinary/metabolic markers.',
    vitalLabel: 'Pelvic Reference',
    vitalValue: 'PSA < 4.0 ng/mL (Ref)',
    biomarkers: [
      { label: 'PSA Reference', value: '< 4.0 ng/mL' },
      { label: 'Age Stratification', value: '40+ years screening' },
      { label: 'Vascular Perfusion', value: 'Pelvic arterial flow' },
      { label: 'Androgen Axis', value: 'Testosterone balance' },
    ],
    functions: [
      'Exocrine prostatic fluid secretion',
      'Bladder-neck & urinary sphincter support',
      'Androgen-responsive metabolic signaling',
    ],
  },
];

const SYSTEMS = ['All', 'Nervous', 'Cardiovascular', 'Respiratory', 'Lymphatic / Oncology', 'Metabolic & Renal', 'Reproductive'];

export default function HumanBodyExplorer() {
  const { isAuthenticated, user } = useAuth();

  // Initialize anatomy view from registered user's gender
  const initialAnatomy = user?.gender === 'female' ? 'female' : 'male';
  const [anatomyGender, setAnatomyGender] = useState(initialAnatomy);

  useEffect(() => {
    if (user?.gender === 'female' || user?.gender === 'male') {
      setAnatomyGender(user.gender);
    }
  }, [user?.gender]);

  const [selectedId, setSelectedId] = useState('heart');
  const [hoveredId, setHoveredId] = useState(null);
  const [systemFilter, setSystemFilter] = useState('All');
  const [detailTab, setDetailTab] = useState('overview'); // 'overview' | 'biomarkers' | 'functions'
  const [livePulse, setLivePulse] = useState(true);
  const [xrayMode, setXrayMode] = useState(false);
  const [showVessels, setShowVessels] = useState(true);
  const [viewSide, setViewSide] = useState('front'); // 'front' | 'back'
  const [bodyBuild, setBodyBuild] = useState('average'); // 'lean' | 'average' | 'athletic' | 'broad'
  const [activeRegion, setActiveRegion] = useState(null);
  const [tilt, setTilt] = useState({ rx: 0, ry: 0 });
  const [zoom, setZoom] = useState(1);
  const [bpmTick, setBpmTick] = useState(72);
  const [history, setHistory] = useState([]);

  const buildScaleX =
    bodyBuild === 'lean' ? 0.91 : bodyBuild === 'athletic' ? 1.06 : bodyBuild === 'broad' ? 1.13 : 1;

  const handleBodyMouseMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width - 0.5;
    const ny = (e.clientY - rect.top) / rect.height - 0.5;
    setTilt({
      rx: Number((-ny * 10).toFixed(2)),
      ry: Number((nx * 12).toFixed(2)),
    });
  };

  const handleBodyMouseLeave = () => {
    setTilt({ rx: 0, ry: 0 });
    setHoveredId(null);
  };

  // Subtle live heart rate micro-oscillation when livePulse is active
  useEffect(() => {
    if (!livePulse) return;
    const timer = setInterval(() => {
      setBpmTick(70 + Math.floor(Math.random() * 5));
    }, 1800);
    return () => clearInterval(timer);
  }, [livePulse]);

  useEffect(() => {
    if (!isAuthenticated) return;
    api
      .get('/history?limit=25')
      .then((res) => {
        if (res.data?.success) {
          const payload = res.data.data;
          setHistory(Array.isArray(payload) ? payload : payload?.predictions ?? []);
        }
      })
      .catch(() => {});
  }, [isAuthenticated]);

  const activeOrgans = useMemo(
    () => BASE_ORGANS.filter((o) => o.genders.includes(anatomyGender)),
    [anatomyGender]
  );

  // Ensure selectedId belongs to current anatomyGender
  useEffect(() => {
    if (!activeOrgans.some((o) => o.id === selectedId)) {
      setSelectedId(anatomyGender === 'female' ? 'pelvic_female' : 'pelvic_male');
    }
  }, [anatomyGender, activeOrgans, selectedId]);

  const latestByDisease = useMemo(() => {
    const map = {};
    for (const item of history) {
      if (item.diseaseSlug && !map[item.diseaseSlug]) {
        map[item.diseaseSlug] = item;
      }
    }
    return map;
  }, [history]);

  const selectedOrgan = useMemo(
    () => activeOrgans.find((o) => o.id === selectedId) || activeOrgans[0],
    [activeOrgans, selectedId]
  );

  const isOrganVisible = (organ) => {
    if (systemFilter === 'All') return true;
    if (systemFilter === 'Metabolic & Renal') return ['Metabolic', 'Renal'].includes(organ.system);
    return organ.system === systemFilter;
  };

  const userLatestForSelected = selectedOrgan?.diseaseSlug
    ? latestByDisease[selectedOrgan.diseaseSlug]
    : null;

  const activeCalloutOrgan =
    activeOrgans.find((o) => o.id === (hoveredId || selectedId)) || selectedOrgan;

  // Realistic anatomical Men vs Women body silhouettes (with sculpted hands/fingers & ankles/feet)
  const silhouettePath =
    anatomyGender === 'female'
      ? `M160 18
         C177 18, 189 30, 190 48
         C194 50, 195 59, 190 62
         C188 76, 179 86, 171 91
         L172 108
         C194 114, 219 124, 229 144
         C236 160, 245 204, 255 262
         L263 277 C266 283, 265 292, 262 298 C260 301, 257 299, 258 292
         L256 303 C255 307, 251 306, 252 299
         L249 305 C247 308, 244 306, 245 298
         L242 294 C240 296, 238 293, 240 286 L243 276
         L224 198
         C218 178, 214 176, 212 194
         L208 234
         C205 248, 204 258, 209 272
         C220 296, 228 320, 226 350
         L213 438 L210 506
         C216 516, 224 524, 222 531 C219 536, 204 536, 194 532 C188 529, 188 520, 190 506
         L183 428 L171 356
         C167 346, 153 346, 149 356
         L137 428 L130 506
         C132 520, 132 529, 126 532 C116 536, 101 536, 98 531 C96 524, 104 516, 110 506
         L107 438 L94 350
         C92 320, 100 296, 111 272
         C116 258, 115 248, 112 234
         L108 194
         C106 176, 102 178, 96 198
         L77 276 L80 286 C82 293, 80 296, 78 294
         L75 298 C76 306, 73 308, 71 305
         L68 299 C69 306, 65 307, 64 303
         L62 292 C63 299, 60 301, 58 298 C55 292, 54 283, 57 277 L65 262
         C75 204, 84 160, 91 144
         C101 124, 126 114, 148 108
         L149 91
         C141 86, 132 76, 130 62
         C125 59, 126 50, 130 48
         C131 30, 143 18, 160 18 Z`
      : `M160 16
         C179 16, 193 29, 194 48
         C198 51, 199 60, 194 64
         C191 79, 182 89, 174 94
         L176 110
         C208 115, 237 125, 246 146
         C254 164, 261 208, 270 266
         L278 282 C281 288, 280 297, 277 303 C275 306, 272 304, 273 297
         L271 308 C270 312, 266 311, 267 304
         L264 310 C262 313, 259 311, 260 303
         L257 298 C255 300, 253 297, 255 290 L254 278
         L232 192
         C227 172, 222 174, 219 194
         L216 254 L220 338
         L213 434 L211 507
         C217 517, 225 526, 223 533 C220 538, 203 538, 194 533 C188 530, 188 521, 189 507
         L183 426 L172 354
         C167 345, 153 345, 148 354
         L137 426 L131 507
         C132 521, 132 530, 126 533 C117 538, 100 538, 97 533 C95 526, 103 517, 109 507
         L107 434 L100 338
         L104 254 L101 194
         C98 174, 93 172, 88 192
         L66 278 L65 290 C67 297, 65 300, 63 298
         L60 303 C61 311, 58 313, 56 310
         L53 304 C54 311, 50 312, 49 308
         L47 297 C48 304, 45 306, 43 303 C40 297, 39 288, 42 282 L50 266
         C59 208, 66 164, 74 146
         C83 125, 112 115, 144 110
         L146 94
         C138 89, 129 79, 126 64
         C121 60, 122 51, 126 48
         C127 29, 141 16, 160 16 Z`;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/80 border border-cyan-800 text-xs font-mono text-cyan-300 mb-2">
            <Eye className="w-3.5 h-3.5" />
            <span>
              Interactive {anatomyGender === 'female' ? 'Women (Female)' : 'Men (Male)'} Anatomy &amp; Telemetry
            </span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
            Live Human Body Organ Explorer
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Personalized to your registered gender ({user?.gender ? user.gender : 'reference'}). Click any organ on the body to inspect biomarkers, live telemetry, and AI predictions.
          </p>
        </div>

        {/* Interactive Controls */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Gender Anatomy Switcher */}
          <div className="inline-flex rounded-xl bg-slate-900 p-1 border border-slate-800">
            <button
              type="button"
              onClick={() => setAnatomyGender('male')}
              className={`px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition flex items-center gap-1.5 ${
                anatomyGender === 'male'
                  ? 'bg-cyan-500 text-slate-950'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              <User className="w-3.5 h-3.5" />
              Men
            </button>
            <button
              type="button"
              onClick={() => setAnatomyGender('female')}
              className={`px-3 py-1.5 rounded-lg text-xs font-mono font-bold transition flex items-center gap-1.5 ${
                anatomyGender === 'female'
                  ? 'bg-pink-500 text-slate-950'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              <User className="w-3.5 h-3.5" />
              Women
            </button>
          </div>

          <button
            type="button"
            onClick={() => setViewSide((v) => (v === 'front' ? 'back' : 'front'))}
            className={`px-3 py-2 rounded-xl text-xs font-mono font-semibold border transition flex items-center gap-1.5 ${
              viewSide === 'back'
                ? 'bg-purple-500/20 text-purple-300 border-purple-500'
                : 'bg-slate-900 text-slate-300 border-slate-800 hover:border-slate-700'
            }`}
          >
            <RotateCcw className="w-3.5 h-3.5" />
            {viewSide === 'front' ? 'Front View' : 'Back View'}
          </button>

          <button
            type="button"
            onClick={() => setXrayMode((x) => !x)}
            className={`px-3 py-2 rounded-xl text-xs font-mono font-semibold border transition flex items-center gap-1.5 ${
              xrayMode
                ? 'bg-sky-500/20 text-sky-300 border-sky-500'
                : 'bg-slate-900 text-slate-300 border-slate-800 hover:border-slate-700'
            }`}
          >
            <Scan className="w-3.5 h-3.5" />
            {xrayMode ? 'X-Ray: ON' : 'X-Ray'}
          </button>

          <button
            type="button"
            onClick={() => setLivePulse((p) => !p)}
            className={`px-3 py-2 rounded-xl text-xs font-mono font-semibold border transition flex items-center gap-1.5 ${
              livePulse
                ? 'bg-emerald-950/70 text-emerald-300 border-emerald-700'
                : 'bg-slate-900 text-slate-400 border-slate-800'
            }`}
          >
            <Activity className={`w-3.5 h-3.5 ${livePulse ? 'animate-pulse' : ''}`} />
            {livePulse ? `${bpmTick} BPM` : 'Paused'}
          </button>
        </div>
      </div>

      {/* System Filter Pills */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-mono text-slate-500 mr-1 flex items-center gap-1">
          <Layers className="w-3.5 h-3.5" /> System Layer:
        </span>
        {SYSTEMS.map((sys) => (
          <button
            key={sys}
            type="button"
            onClick={() => setSystemFilter(sys)}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition ${
              systemFilter === sys
                ? 'bg-cyan-500 text-slate-950 font-bold'
                : 'bg-slate-900 text-slate-300 border border-slate-800 hover:bg-slate-800'
            }`}
          >
            {sys}
          </button>
        ))}
      </div>

      {/* Main Split View */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left: Live Interactive Human Body SVG (5 cols) */}
        <div className="lg:col-span-5 rounded-3xl bg-gradient-to-b from-slate-900 via-slate-950 to-slate-900 border border-slate-800 p-5 relative overflow-hidden shadow-2xl">
          {/* Canvas Top Toolbar */}
          <div className="flex items-center justify-between mb-3 gap-2">
            <span className="text-xs font-mono text-slate-400 truncate">
              {user?.name ? `${user.name} (${anatomyGender === 'female' ? 'Women' : 'Men'})` : `${anatomyGender === 'female' ? 'Women' : 'Men'} Anatomy`}
            </span>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setShowVessels((v) => !v)}
                className={`px-2 py-1 rounded-lg text-[10px] font-mono border transition ${
                  showVessels
                    ? 'bg-rose-950/60 text-rose-300 border-rose-800'
                    : 'bg-slate-950 text-slate-500 border-slate-800'
                }`}
              >
                Vessels
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.9, Number((z - 0.15).toFixed(2))))}
                className="p-1 rounded-lg bg-slate-950 border border-slate-800 text-slate-400 hover:text-white"
                title="Zoom out"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(1.45, Number((z + 0.15).toFixed(2))))}
                className="p-1 rounded-lg bg-slate-950 border border-slate-800 text-slate-400 hover:text-white"
                title="Zoom in"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setZoom(1)}
                className="p-1 rounded-lg bg-slate-950 border border-slate-800 text-slate-400 hover:text-white"
                title="Reset zoom"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Body Build Morph Bar */}
          <div className="flex items-center justify-between gap-2 mb-3 text-[11px] font-mono">
            <span className="text-slate-500">Body Shape:</span>
            <div className="flex items-center gap-1">
              {['lean', 'average', 'athletic', 'broad'].map((b) => (
                <button
                  key={b}
                  type="button"
                  onClick={() => setBodyBuild(b)}
                  className={`px-2 py-0.5 rounded-md capitalize transition border ${
                    bodyBuild === b
                      ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/70 font-bold'
                      : 'bg-slate-950 text-slate-400 border-slate-800 hover:text-white'
                  }`}
                >
                  {b}
                </button>
              ))}
            </div>
          </div>

          <div
            onMouseMove={handleBodyMouseMove}
            onMouseLeave={handleBodyMouseLeave}
            className="relative flex justify-center overflow-hidden rounded-2xl bg-slate-950/60 border border-slate-800/70 py-2"
            style={{ perspective: '900px' }}
          >
            {activeRegion && (
              <div className="absolute top-2.5 left-2.5 z-10 px-2.5 py-1 rounded-lg bg-slate-900/90 border border-cyan-500/40 text-[10px] font-mono text-cyan-300">
                Region: {activeRegion} ({viewSide.toUpperCase()})
              </div>
            )}
            <svg
              viewBox="0 0 320 550"
              style={{
                transform: `rotateX(${tilt.rx}deg) rotateY(${tilt.ry}deg) scale(${zoom})`,
                transition: 'transform 160ms ease-out',
              }}
              className="w-full max-w-[330px] h-auto select-none"
              role="img"
              aria-label="Interactive Human Body Organ Diagram"
            >
              <defs>
                <radialGradient id="bodyGlow2" cx="50%" cy="38%" r="58%">
                  <stop offset="0%" stopColor={xrayMode ? '#0284c7' : '#0891b2'} stopOpacity={xrayMode ? '0.32' : '0.18'} />
                  <stop offset="100%" stopColor="#020617" stopOpacity="0" />
                </radialGradient>
                {/* Realistic 3D Anatomical Skin-Glass Gradient */}
                <linearGradient id="bodyFillGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor={xrayMode ? '#075985' : '#1e293b'} stopOpacity={xrayMode ? '0.55' : '0.88'} />
                  <stop offset="35%" stopColor={xrayMode ? '#0c4a6e' : '#334155'} stopOpacity={xrayMode ? '0.35' : '0.68'} />
                  <stop offset="65%" stopColor={xrayMode ? '#0c4a6e' : '#293548'} stopOpacity={xrayMode ? '0.35' : '0.68'} />
                  <stop offset="100%" stopColor={xrayMode ? '#075985' : '#0f172a'} stopOpacity={xrayMode ? '0.55' : '0.92'} />
                </linearGradient>
                {/* Organ 3D Gradients */}
                <radialGradient id="brainGrad" cx="40%" cy="35%" r="65%">
                  <stop offset="0%" stopColor="#e879f9" />
                  <stop offset="55%" stopColor="#9333ea" />
                  <stop offset="100%" stopColor="#581c87" />
                </radialGradient>
                <linearGradient id="lungGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#7dd3fc" stopOpacity="0.88" />
                  <stop offset="55%" stopColor="#0284c7" stopOpacity="0.68" />
                  <stop offset="100%" stopColor="#0c4a6e" stopOpacity="0.85" />
                </linearGradient>
                <radialGradient id="heartGrad" cx="38%" cy="32%" r="70%">
                  <stop offset="0%" stopColor="#fb7185" />
                  <stop offset="55%" stopColor="#e11d48" />
                  <stop offset="100%" stopColor="#881337" />
                </radialGradient>
                <linearGradient id="liverGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                  <stop offset="0%" stopColor="#d97706" />
                  <stop offset="55%" stopColor="#9a3412" />
                  <stop offset="100%" stopColor="#451a03" />
                </linearGradient>
                <radialGradient id="stomachGrad" cx="40%" cy="35%" r="65%">
                  <stop offset="0%" stopColor="#34d399" />
                  <stop offset="60%" stopColor="#059669" />
                  <stop offset="100%" stopColor="#064e3b" />
                </radialGradient>
                <radialGradient id="kidneyGrad" cx="35%" cy="35%" r="70%">
                  <stop offset="0%" stopColor="#f472b6" />
                  <stop offset="60%" stopColor="#be185d" />
                  <stop offset="100%" stopColor="#500724" />
                </radialGradient>
                <filter id="organGlow2">
                  <feGaussianBlur stdDeviation="3.5" result="coloredBlur" />
                  <feMerge>
                    <feMergeNode in="coloredBlur" />
                    <feMergeNode in="SourceGraphic" />
                  </feMerge>
                </filter>
                <filter id="organShadow">
                  <feDropShadow dx="0" dy="2" stdDeviation="2.5" floodColor="#020617" floodOpacity="0.65" />
                </filter>
              </defs>

              <rect x="0" y="0" width="320" height="550" fill="url(#bodyGlow2)" rx="18" />

              {/* Body Silhouette with Dynamic Body Shape & 3D Anatomical Shading */}
              <g transform={`translate(160, 0) scale(${buildScaleX}, 1) translate(-160, 0)`}>
                <path
                  d={silhouettePath}
                  fill="url(#bodyFillGrad)"
                  stroke={xrayMode ? '#38bdf8' : '#475569'}
                  strokeWidth={xrayMode ? '2' : '1.8'}
                />

                {/* Clickable Body Regions */}
                <rect
                  x="120" y="16" width="80" height="80" rx="20" fill="transparent"
                  className="cursor-pointer"
                  onClick={() => { setActiveRegion('Head & Cranium'); setSelectedId('brain'); }}
                />
                <rect
                  x="95" y="114" width="130" height="95" rx="18" fill="transparent"
                  className="cursor-pointer"
                  onClick={() => { setActiveRegion('Thorax & Chest'); setSelectedId('heart'); }}
                />
                <rect
                  x="105" y="210" width="110" height="82" rx="14" fill="transparent"
                  className="cursor-pointer"
                  onClick={() => { setActiveRegion('Abdomen & Viscera'); setSelectedId(viewSide === 'back' ? 'kidneys' : 'liver'); }}
                />
                <rect
                  x="100" y="294" width="120" height="58" rx="14" fill="transparent"
                  className="cursor-pointer"
                  onClick={() => {
                    setActiveRegion('Pelvic Region');
                    setSelectedId(anatomyGender === 'female' ? 'pelvic_female' : 'pelvic_male');
                  }}
                />

                {/* Front vs Back Anatomical Contours */}
                {viewSide === 'front' ? (
                  <g fill="none" stroke={xrayMode ? '#38bdf8' : '#64748b'} strokeOpacity={xrayMode ? '0.35' : '0.28'} strokeWidth="1.2">
                    <path d="M126 118 Q144 123 156 118" />
                    <path d="M194 118 Q176 123 164 118" />
                    <line x1="160" y1="120" x2="160" y2="288" strokeDasharray={xrayMode ? '3 3' : undefined} />
                    <path d="M118 202 Q138 214 156 206" />
                    <path d="M202 202 Q182 214 164 206" />
                    <path d="M138 258 Q160 264 182 258" />
                  </g>
                ) : (
                  <g fill="none" stroke={xrayMode ? '#38bdf8' : '#94a3b8'} strokeOpacity="0.4" strokeWidth="1.3">
                    {/* Posterior Vertebral Column */}
                    <line x1="160" y1="88" x2="160" y2="332" strokeWidth="3" strokeDasharray="4 3" />
                    {/* Scapulae (Shoulder Blades) */}
                    <path d="M116 138 Q138 148 142 182 Q122 178 116 138 Z" />
                    <path d="M204 138 Q182 148 178 182 Q198 178 204 138 Z" />
                    {/* Posterior Pelvic / Gluteal Contour */}
                    <path d="M112 318 Q135 344 158 334" />
                    <path d="M208 318 Q185 344 162 334" />
                  </g>
                )}
              </g>

              {/* X-Ray Ribcage & Spine */}
              {xrayMode && (
                <g stroke="#7dd3fc" strokeOpacity="0.4" strokeWidth="1.4" fill="none">
                  <line x1="160" y1="95" x2="160" y2="322" strokeDasharray="3 3" />
                  {[132, 145, 158, 171, 184, 197].map((ry) => (
                    <path key={ry} d={`M116 ${ry} Q160 ${ry + 14} 204 ${ry}`} />
                  ))}
                  {/* Pelvic iliac crests */}
                  <path d="M114 294 Q134 328 160 332 Q186 328 206 294" />
                </g>
              )}

              {/* Detailed Systemic Blood Vessels (Arterial Red + Venous Blue + Neural) */}
              {showVessels && (
                <g
                  fill="none"
                  transform={`translate(160, 0) scale(${buildScaleX}, 1) translate(-160, 0)`}
                  className={livePulse ? 'animate-pulse' : ''}
                >
                  {/* Central Spinal / Neural Pathway */}
                  <path d="M160 66 L160 320" stroke="#a855f7" strokeOpacity="0.4" strokeWidth="1.2" strokeDasharray="3 3" />

                  {/* ARTERIAL SYSTEM (Oxygenated Red) */}
                  <g stroke="#f43f5e" strokeOpacity="0.72" strokeLinecap="round">
                    {/* Carotid Arteries to Brain */}
                    <path d="M162 142 L156 92 Q153 72 150 56" strokeWidth="1.5" />
                    <path d="M163 142 L166 92 Q168 72 170 56" strokeWidth="1.5" />
                    {/* Descending Thoracic & Abdominal Aorta */}
                    <path d="M162 152 L162 322" strokeWidth="2.4" />
                    {/* Subclavian -> Brachial -> Radial/Ulnar -> Hands & Fingers */}
                    <path d="M162 132 Q196 132 224 148 L244 220 L256 276 L260 296 M256 276 L248 298" strokeWidth="1.4" />
                    <path d="M162 132 Q124 132 96 148 L76 220 L64 276 L60 296 M64 276 L72 298" strokeWidth="1.4" />
                    {/* Hepatic, Splenic & Renal Arteries */}
                    <path d="M162 222 L134 224 M162 232 L180 236 M162 270 L138 272 M162 268 L182 268" strokeWidth="1.2" />
                    {/* Common Iliac -> Femoral -> Popliteal -> Tibial -> Feet */}
                    <path d="M162 322 L186 355 L196 432 L198 510 L212 526 M198 510 L195 528" strokeWidth="1.6" />
                    <path d="M162 322 L134 355 L124 432 L122 510 L108 526 M122 510 L125 528" strokeWidth="1.6" />
                  </g>

                  {/* VENOUS SYSTEM (Deoxygenated Blue) */}
                  <g stroke="#38bdf8" strokeOpacity="0.65" strokeLinecap="round">
                    {/* Jugular Veins from Brain */}
                    <path d="M153 58 Q151 78 153 98 L156 144" strokeWidth="1.3" />
                    <path d="M168 58 Q171 78 169 98 L159 144" strokeWidth="1.3" />
                    {/* Superior & Inferior Vena Cava */}
                    <path d="M156 144 L156 324" strokeWidth="2.2" />
                    {/* Cephalic & Basilic Veins from Hands */}
                    <path d="M156 138 Q192 138 220 154 L240 225 L252 280 L254 298" strokeWidth="1.2" />
                    <path d="M156 138 Q128 138 100 154 L80 225 L68 280 L66 298" strokeWidth="1.2" />
                    {/* Iliac, Femoral & Saphenous Veins from Feet */}
                    <path d="M156 324 L181 358 L191 434 L193 512 L206 528" strokeWidth="1.4" />
                    <path d="M156 324 L139 358 L129 434 L127 512 L114 528" strokeWidth="1.4" />
                  </g>
                </g>
              )}

              {/* 1. BRAIN (Hemispheres + Gyri + Cerebellum) */}
              {isOrganVisible(BASE_ORGANS[0]) && (
                <g
                  onClick={() => setSelectedId('brain')}
                  onMouseEnter={() => setHoveredId('brain')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer transition-opacity"
                  filter={selectedId === 'brain' ? 'url(#organGlow2)' : 'url(#organShadow)'}
                >
                  <path
                    d="M160 30 C142 30, 136 44, 138 56 C139 64, 147 68, 158 67 L158 31 Z"
                    fill="url(#brainGrad)"
                    fillOpacity={selectedId === 'brain' ? 0.96 : 0.72}
                    stroke="#f3e8ff"
                    strokeWidth={selectedId === 'brain' ? 1.8 : 0.9}
                    className={livePulse ? 'animate-pulse' : ''}
                  />
                  <path
                    d="M160 30 C178 30, 184 44, 182 56 C181 64, 173 68, 162 67 L162 31 Z"
                    fill="url(#brainGrad)"
                    fillOpacity={selectedId === 'brain' ? 0.96 : 0.72}
                    stroke="#f3e8ff"
                    strokeWidth={selectedId === 'brain' ? 1.8 : 0.9}
                    className={livePulse ? 'animate-pulse' : ''}
                  />
                  {/* Gyri sulci folds */}
                  <path
                    d="M144 43 Q151 39 156 44 M142 53 Q150 49 156 54 M164 44 Q169 39 176 43 M164 54 Q170 49 178 53"
                    stroke="#faf5ff"
                    strokeOpacity="0.7"
                    strokeWidth="1"
                    fill="none"
                  />
                  {/* Cerebellum */}
                  <ellipse cx="160" cy="69" rx="11" ry="4.5" fill="#7e22ce" fillOpacity="0.85" />
                </g>
              )}

              {/* 2. LUNGS (Trachea + Lobed Pleural Chambers + Bronchi) */}
              {isOrganVisible(BASE_ORGANS[2]) && (
                <g
                  onClick={() => setSelectedId('lungs')}
                  onMouseEnter={() => setHoveredId('lungs')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'lungs' ? 'url(#organGlow2)' : 'url(#organShadow)'}
                >
                  {/* Trachea */}
                  <path d="M157 98 L157 136 L146 148 M163 98 L163 136 L174 148" stroke="#bae6fd" strokeWidth="2.2" fill="none" strokeOpacity="0.75" />
                  {/* Right Lung (3 lobes) */}
                  <path
                    d="M153 132 C133 128, 114 148, 112 184 C111 200, 126 206, 146 200 C152 197, 155 186, 154 170 Z"
                    fill="url(#lungGrad)"
                    fillOpacity={selectedId === 'lungs' ? 0.92 : 0.62}
                    stroke="#bae6fd"
                    strokeWidth={selectedId === 'lungs' ? 1.8 : 0.9}
                  />
                  {/* Left Lung (2 lobes + cardiac notch) */}
                  <path
                    d="M167 132 C187 128, 206 148, 208 184 C209 200, 194 206, 176 200 C170 197, 168 189, 172 178 C176 168, 168 156, 166 150 Z"
                    fill="url(#lungGrad)"
                    fillOpacity={selectedId === 'lungs' ? 0.92 : 0.62}
                    stroke="#bae6fd"
                    strokeWidth={selectedId === 'lungs' ? 1.8 : 0.9}
                  />
                  {/* Lobar fissures & bronchioles */}
                  <path d="M116 168 Q134 172 152 166 M174 172 Q190 176 205 168" stroke="#e0f2fe" strokeOpacity="0.45" strokeWidth="1" fill="none" />
                </g>
              )}

              {/* 3. BREAST / THORACIC LYMPHATIC */}
              {isOrganVisible(BASE_ORGANS[3]) && (
                <g
                  onClick={() => setSelectedId('breast')}
                  onMouseEnter={() => setHoveredId('breast')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'breast' ? 'url(#organGlow2)' : undefined}
                >
                  <ellipse
                    cx="132"
                    cy="177"
                    rx={anatomyGender === 'female' ? 15 : 10}
                    ry={anatomyGender === 'female' ? 13 : 8}
                    fill="#06b6d4"
                    fillOpacity={selectedId === 'breast' ? 0.65 : 0.25}
                    stroke="#67e8f9"
                    strokeWidth={selectedId === 'breast' ? 2 : 1}
                    strokeDasharray="3 2"
                  />
                  <ellipse
                    cx="188"
                    cy="177"
                    rx={anatomyGender === 'female' ? 15 : 10}
                    ry={anatomyGender === 'female' ? 13 : 8}
                    fill="#06b6d4"
                    fillOpacity={selectedId === 'breast' ? 0.65 : 0.25}
                    stroke="#67e8f9"
                    strokeWidth={selectedId === 'breast' ? 2 : 1}
                    strokeDasharray="3 2"
                  />
                </g>
              )}

              {/* 4. HEART (Aortic Arch + Tilted Apex + Coronary Vessels) */}
              {isOrganVisible(BASE_ORGANS[1]) && (
                <g
                  onClick={() => setSelectedId('heart')}
                  onMouseEnter={() => setHoveredId('heart')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'heart' ? 'url(#organGlow2)' : 'url(#organShadow)'}
                >
                  {/* Aortic Arch */}
                  <path
                    d="M159 156 C158 142, 168 139, 171 151"
                    stroke="#fb7185"
                    strokeWidth="4"
                    fill="none"
                    strokeLinecap="round"
                  />
                  {/* Main Cardiac Muscle */}
                  <path
                    d="M161 155 C154 147, 143 153, 146 167 C149 179, 163 189, 171 193 C177 187, 184 174, 181 162 C178 151, 168 149, 161 155 Z"
                    fill="url(#heartGrad)"
                    fillOpacity={selectedId === 'heart' ? 1 : 0.85}
                    stroke="#fecdd3"
                    strokeWidth={selectedId === 'heart' ? 2 : 1}
                    className={livePulse ? 'animate-pulse' : ''}
                  />
                  {/* Coronary artery branch */}
                  <path d="M160 160 Q164 172 169 185 M163 169 L174 174" stroke="#ffe4e6" strokeOpacity="0.65" strokeWidth="1" fill="none" />
                </g>
              )}

              {/* 5. LIVER (Right & Left Hepatic Lobes) */}
              {isOrganVisible(BASE_ORGANS[4]) && (
                <g
                  onClick={() => setSelectedId('liver')}
                  onMouseEnter={() => setHoveredId('liver')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'liver' ? 'url(#organGlow2)' : 'url(#organShadow)'}
                >
                  <path
                    d="M115 216 C128 206, 162 208, 171 218 C164 226, 152 228, 144 234 C132 243, 117 244, 113 232 Z"
                    fill="url(#liverGrad)"
                    fillOpacity={selectedId === 'liver' ? 0.96 : 0.82}
                    stroke="#fde68a"
                    strokeWidth={selectedId === 'liver' ? 1.8 : 0.9}
                  />
                  {/* Falciform ligament */}
                  <line x1="149" y1="210" x2="147" y2="231" stroke="#fef3c7" strokeOpacity="0.45" strokeWidth="1.2" />
                </g>
              )}

              {/* 6. STOMACH & PANCREAS */}
              {isOrganVisible(BASE_ORGANS[5]) && (
                <g
                  onClick={() => setSelectedId('stomach')}
                  onMouseEnter={() => setHoveredId('stomach')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'stomach' ? 'url(#organGlow2)' : 'url(#organShadow)'}
                >
                  {/* Pancreas tail tucked behind */}
                  <path
                    d="M156 248 Q174 246 196 239"
                    stroke="#fbbf24"
                    strokeWidth="5"
                    strokeLinecap="round"
                    strokeOpacity="0.7"
                    fill="none"
                  />
                  {/* J-shaped Stomach */}
                  <path
                    d="M162 215 C178 212, 198 225, 196 244 C194 257, 176 263, 163 255 C154 249, 156 238, 163 235 C166 231, 161 224, 162 215 Z"
                    fill="url(#stomachGrad)"
                    fillOpacity={selectedId === 'stomach' ? 0.95 : 0.8}
                    stroke="#a7f3d0"
                    strokeWidth={selectedId === 'stomach' ? 1.8 : 0.9}
                  />
                </g>
              )}

              {/* 7. KIDNEYS (Bean-shaped with Ureters) */}
              {isOrganVisible(BASE_ORGANS[6]) && (
                <g
                  onClick={() => setSelectedId('kidneys')}
                  onMouseEnter={() => setHoveredId('kidneys')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'kidneys' ? 'url(#organGlow2)' : 'url(#organShadow)'}
                >
                  {/* Ureters */}
                  <path d="M139 276 Q144 298 153 318 M181 271 Q176 296 167 318" stroke="#f9a8d4" strokeOpacity="0.5" strokeWidth="1.2" fill="none" />
                  {/* Right Kidney (anatomically slightly lower) */}
                  <path
                    d="M133 261 C124 261, 122 287, 134 287 C141 287, 141 280, 138 274 C141 268, 140 261, 133 261 Z"
                    fill="url(#kidneyGrad)"
                    fillOpacity={selectedId === 'kidneys' ? 0.96 : 0.8}
                    stroke="#fbcfe8"
                    strokeWidth={selectedId === 'kidneys' ? 1.8 : 0.9}
                  />
                  {/* Left Kidney */}
                  <path
                    d="M187 256 C196 256, 198 282, 186 282 C179 282, 179 275, 182 269 C179 263, 180 256, 187 256 Z"
                    fill="url(#kidneyGrad)"
                    fillOpacity={selectedId === 'kidneys' ? 0.96 : 0.8}
                    stroke="#fbcfe8"
                    strokeWidth={selectedId === 'kidneys' ? 1.8 : 0.9}
                  />
                </g>
              )}

              {/* 8. GENDER-SPECIFIC PELVIC ORGAN */}
              {anatomyGender === 'female' && isOrganVisible(BASE_ORGANS[7]) && (
                <g
                  onClick={() => setSelectedId('pelvic_female')}
                  onMouseEnter={() => setHoveredId('pelvic_female')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'pelvic_female' ? 'url(#organGlow2)' : undefined}
                >
                  <path
                    d="M148 310 Q160 302 172 310 L166 332 Q160 338 154 332 Z"
                    fill="#f472b6"
                    fillOpacity={selectedId === 'pelvic_female' ? 0.92 : 0.55}
                    stroke="#fbcfe8"
                    strokeWidth={selectedId === 'pelvic_female' ? 2.2 : 1.2}
                  />
                  <circle cx="139" cy="312" r="5" fill="#f472b6" fillOpacity="0.75" />
                  <circle cx="181" cy="312" r="5" fill="#f472b6" fillOpacity="0.75" />
                </g>
              )}

              {anatomyGender === 'male' && isOrganVisible(BASE_ORGANS[8]) && (
                <g
                  onClick={() => setSelectedId('pelvic_male')}
                  onMouseEnter={() => setHoveredId('pelvic_male')}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer"
                  filter={selectedId === 'pelvic_male' ? 'url(#organGlow2)' : undefined}
                >
                  <ellipse
                    cx="160"
                    cy="320"
                    rx="12"
                    ry="10"
                    fill="#60a5fa"
                    fillOpacity={selectedId === 'pelvic_male' ? 0.92 : 0.55}
                    stroke="#bfdbfe"
                    strokeWidth={selectedId === 'pelvic_male' ? 2.2 : 1.2}
                  />
                </g>
              )}

              {/* Active Callout Leader Line & Label */}
              {activeCalloutOrgan?.callout && (
                <g pointerEvents="none">
                  <line
                    x1={activeCalloutOrgan.callout.x}
                    y1={activeCalloutOrgan.callout.y}
                    x2={activeCalloutOrgan.callout.lx}
                    y2={activeCalloutOrgan.callout.ly}
                    stroke={activeCalloutOrgan.accent}
                    strokeWidth="1.5"
                    strokeDasharray="3 2"
                  />
                  <circle
                    cx={activeCalloutOrgan.callout.x}
                    cy={activeCalloutOrgan.callout.y}
                    r="3.5"
                    fill={activeCalloutOrgan.accent}
                  />
                  <text
                    x={activeCalloutOrgan.callout.lx}
                    y={activeCalloutOrgan.callout.ly - 5}
                    textAnchor={activeCalloutOrgan.callout.lx > 160 ? 'end' : 'start'}
                    fill="#f8fafc"
                    fontSize="10"
                    fontFamily="monospace"
                    fontWeight="bold"
                  >
                    {activeCalloutOrgan.shortName}
                  </text>
                </g>
              )}
            </svg>
          </div>

          {/* Quick Organ Selector Strip */}
          <div className="mt-4 pt-3 border-t border-slate-800 flex flex-wrap gap-1.5 justify-center">
            {activeOrgans.map((org) => (
              <button
                key={org.id}
                type="button"
                onClick={() => setSelectedId(org.id)}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-mono transition border ${
                  selectedId === org.id
                    ? 'bg-slate-800 text-white border-cyan-500'
                    : 'bg-slate-950 text-slate-400 border-slate-800 hover:text-slate-200'
                }`}
              >
                {org.shortName}
              </button>
            ))}
          </div>
        </div>

        {/* Right: Detailed Organ Inspector (7 cols) */}
        <div className="lg:col-span-7 space-y-6">
          <div className="rounded-3xl bg-slate-900/80 border border-slate-800 p-6 sm:p-8 space-y-6 shadow-xl">
            {/* Organ Header */}
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <div className="flex items-center gap-2 mb-2">
                  <span
                    className={`px-2.5 py-0.5 rounded-full text-[11px] font-mono font-bold border ${selectedOrgan.badgeClass}`}
                  >
                    {selectedOrgan.moduleStatus}
                  </span>
                  <span className="text-xs font-mono text-slate-400">
                    System: {selectedOrgan.system}
                  </span>
                </div>
                <h2 className="text-2xl font-extrabold text-white tracking-tight">
                  {selectedOrgan.name}
                </h2>
              </div>

              <div className="p-3 rounded-2xl bg-slate-950 border border-slate-800 text-right">
                <div className="text-[10px] font-mono uppercase text-slate-500">
                  {selectedOrgan.vitalLabel}
                </div>
                <div className="text-xs font-mono font-bold text-cyan-300 mt-0.5">
                  {selectedOrgan.id === 'heart' && livePulse
                    ? `${bpmTick} BPM • 118/76 mmHg`
                    : selectedOrgan.vitalValue}
                </div>
              </div>
            </div>

            {/* Organ Detail Tabs */}
            <div className="flex gap-2 border-b border-slate-800 pb-3">
              {[
                { id: 'overview', label: 'Overview & Status' },
                { id: 'biomarkers', label: 'Biomarkers' },
                { id: 'functions', label: 'Functions & AI' },
              ].map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setDetailTab(t.id)}
                  className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition ${
                    detailTab === t.id
                      ? 'bg-cyan-500 text-slate-950'
                      : 'bg-slate-950 text-slate-400 hover:text-white border border-slate-800'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {detailTab === 'overview' && (
              <div className="space-y-4">
                <p className="text-sm text-slate-300 leading-relaxed">{selectedOrgan.summary}</p>

                {selectedOrgan.diseaseSlug && (
                  <div className="p-4 rounded-2xl bg-slate-950/90 border border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    {userLatestForSelected ? (
                      <>
                        <div className="space-y-1">
                          <div className="text-[11px] font-mono text-slate-400 flex items-center gap-1.5">
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                            Your Latest Prediction ({userLatestForSelected.modelName})
                          </div>
                          <div className="text-sm font-bold text-white">
                            {userLatestForSelected.predictedClass} &bull;{' '}
                            <span className="text-cyan-400 font-mono">
                              {formatPct(userLatestForSelected.predictionScore)}
                            </span>
                          </div>
                        </div>
                        <span className="text-[11px] font-mono text-slate-500 flex items-center gap-1">
                          <Clock className="w-3 h-3" />
                          {new Date(userLatestForSelected.createdAt).toLocaleDateString()}
                        </span>
                      </>
                    ) : (
                      <div className="text-xs text-slate-400 flex items-center gap-2">
                        <Info className="w-4 h-4 text-cyan-400 shrink-0" />
                        <span>
                          {isAuthenticated
                            ? `No saved ${selectedOrgan.shortName} predictions yet. Run an inference in the linked studio to track it here.`
                            : 'Sign in to view your personal organ prediction history alongside this anatomy view.'}
                        </span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {detailTab === 'biomarkers' && (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {selectedOrgan.biomarkers.map((bm) => (
                  <div
                    key={bm.label}
                    className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800 flex items-center justify-between"
                  >
                    <span className="text-xs font-semibold text-slate-200">{bm.label}</span>
                    <span className="text-xs font-mono text-cyan-400">{bm.value}</span>
                  </div>
                ))}
              </div>
            )}

            {detailTab === 'functions' && (
              <ul className="space-y-2.5">
                {selectedOrgan.functions.map((fn) => (
                  <li key={fn} className="flex items-center gap-2.5 text-xs text-slate-300 p-2.5 rounded-xl bg-slate-950/70 border border-slate-800/80">
                    <Sparkles className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                    <span>{fn}</span>
                  </li>
                ))}
              </ul>
            )}

            {/* Action Buttons */}
            {selectedOrgan.studioPath && (
              <div className="pt-4 border-t border-slate-800 flex flex-wrap gap-3">
                <Link
                  to={selectedOrgan.studioPath}
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-sm shadow-lg shadow-cyan-500/20 transition"
                >
                  <Cpu className="w-4 h-4" />
                  Launch {selectedOrgan.shortName} AI Studio
                  <ArrowRight className="w-4 h-4" />
                </Link>
                {selectedOrgan.explainPath && (
                  <Link
                    to={selectedOrgan.explainPath}
                    className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-sm border border-slate-700 transition"
                  >
                    <Brain className="w-4 h-4 text-purple-400" />
                    SHAP Explainability
                  </Link>
                )}
              </div>
            )}
          </div>

          {/* Disclaimer */}
          <div className="p-4 rounded-2xl bg-amber-950/30 border border-amber-800/60 flex items-start gap-3">
            <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
            <p className="text-xs text-amber-200/90 leading-relaxed">
              <strong className="text-amber-300">Educational &amp; Research Visualization:</strong>{' '}
              Organ telemetry and reference ranges are illustrative academic summaries. AI module outputs are research benchmarks and not clinical diagnoses.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
