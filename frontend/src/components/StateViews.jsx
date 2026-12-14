import React from 'react'
import { AlertTriangle, Loader2, Inbox } from 'lucide-react'

export function LoadingState({ message = 'Loading data...' }) {
  return (
    <div className="soc-card rounded-xl p-10 flex flex-col items-center justify-center gap-3 text-slate-400">
      <Loader2 className="w-7 h-7 text-cyan-400 animate-spin" />
      <p className="text-sm">{message}</p>
    </div>
  )
}

export function ErrorState({ title = 'Error', message, onRetry }) {
  return (
    <div className="rounded-xl p-6 bg-rose-950/30 border border-rose-500/30 flex items-start gap-3">
      <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
      <div className="flex-1">
        <h3 className="text-sm font-semibold text-rose-200">{title}</h3>
        <p className="text-xs text-rose-300/90 mt-1 leading-relaxed">{message}</p>
        {onRetry && (
          <button
            onClick={onRetry}
            className="mt-3 px-3 py-1.5 text-xs font-medium rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 border border-rose-500/30 transition cursor-pointer"
          >
            Retry
          </button>
        )}
      </div>
    </div>
  )
}

export function EmptyState({ title, description, icon: Icon = Inbox, action }) {
  return (
    <div className="soc-card-subtle rounded-xl p-10 flex flex-col items-center justify-center text-center gap-2">
      <div className="p-3 rounded-full bg-slate-800/80 border border-slate-700/60 text-slate-400 mb-1">
        <Icon className="w-6 h-6" />
      </div>
      <h3 className="text-sm font-semibold text-slate-200">{title}</h3>
      <p className="text-xs text-slate-400 max-w-md leading-relaxed">{description}</p>
      {action && <div className="mt-3">{action}</div>}
    </div>
  )
}
