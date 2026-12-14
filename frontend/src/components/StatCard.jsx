import React from 'react'

export function StatCard({ label, value, subtext, icon: Icon, accent = 'cyan' }) {
  const accentMap = {
    cyan: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20',
    blue: 'text-blue-400 bg-blue-500/10 border-blue-500/20',
    emerald: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
    rose: 'text-rose-400 bg-rose-500/10 border-rose-500/20',
    amber: 'text-amber-400 bg-amber-500/10 border-amber-500/20',
    slate: 'text-slate-300 bg-slate-500/10 border-slate-500/20',
  }
  const badgeClasses = accentMap[accent] || accentMap.cyan

  return (
    <div className="soc-card rounded-xl p-4 flex flex-col justify-between gap-3">
      <div className="flex items-start justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {label}
        </span>
        {Icon && (
          <div className={`p-2 rounded-lg border ${badgeClasses}`}>
            <Icon className="w-4 h-4" />
          </div>
        )}
      </div>
      <div>
        <div className="text-2xl font-semibold tracking-tight text-slate-50 font-mono">
          {value}
        </div>
        {subtext && (
          <p className="text-xs text-slate-400 mt-1 leading-relaxed">{subtext}</p>
        )}
      </div>
    </div>
  )
}
