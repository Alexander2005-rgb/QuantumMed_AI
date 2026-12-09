import React from 'react';

export default function MetricCard({ title, value, subtitle, icon: Icon, badge, color = 'cyan' }) {
  const colorMap = {
    cyan: {
      card: 'border-cyan-500/20 hover:border-cyan-400/45 hover:shadow-cyan-950/40',
      topBar: 'from-cyan-400 via-teal-400 to-transparent',
      iconWrap: 'bg-cyan-500/10 border-cyan-500/25 text-cyan-400',
      badge: 'bg-cyan-950/70 text-cyan-300 border-cyan-800/70',
    },
    purple: {
      card: 'border-purple-500/20 hover:border-purple-400/45 hover:shadow-purple-950/40',
      topBar: 'from-purple-400 via-indigo-400 to-transparent',
      iconWrap: 'bg-purple-500/10 border-purple-500/25 text-purple-400',
      badge: 'bg-purple-950/70 text-purple-300 border-purple-800/70',
    },
    emerald: {
      card: 'border-emerald-500/20 hover:border-emerald-400/45 hover:shadow-emerald-950/40',
      topBar: 'from-emerald-400 via-teal-400 to-transparent',
      iconWrap: 'bg-emerald-500/10 border-emerald-500/25 text-emerald-400',
      badge: 'bg-emerald-950/70 text-emerald-300 border-emerald-800/70',
    },
    amber: {
      card: 'border-amber-500/20 hover:border-amber-400/45 hover:shadow-amber-950/40',
      topBar: 'from-amber-400 via-orange-400 to-transparent',
      iconWrap: 'bg-amber-500/10 border-amber-500/25 text-amber-400',
      badge: 'bg-amber-950/70 text-amber-300 border-amber-800/70',
    },
  };

  const palette = colorMap[color] || colorMap.cyan;

  return (
    <div
      className={`p-5 rounded-2xl bg-slate-900/65 backdrop-blur-xl border ${palette.card} relative overflow-hidden group transition-all duration-300 hover:-translate-y-0.5 shadow-xl shadow-black/25`}
    >
      <div className={`absolute top-0 inset-x-0 h-[2px] bg-gradient-to-r ${palette.topBar} opacity-75`} />
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-mono font-semibold text-slate-400 uppercase tracking-wider">
          {title}
        </span>
        {Icon && (
          <div className={`p-2 rounded-xl border ${palette.iconWrap} transition-transform duration-300 group-hover:scale-105`}>
            <Icon className="w-4 h-4" />
          </div>
        )}
      </div>
      <div className="mt-3.5 flex items-baseline flex-wrap gap-2">
        <span className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight tabular-nums">
          {value}
        </span>
        {badge && (
          <span className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${palette.badge}`}>
            {badge}
          </span>
        )}
      </div>
      {subtitle && <p className="mt-1.5 text-xs text-slate-400 font-sans leading-relaxed">{subtitle}</p>}
    </div>
  );
}
