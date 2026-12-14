import React, { useState } from 'react'
import {
  LayoutDashboard,
  FileSpreadsheet,
  Network,
  Sparkles,
  Database,
  PlayCircle,
  ShieldCheck,
  Menu,
  X,
} from 'lucide-react'

export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'traffic', label: 'Traffic Analysis', icon: FileSpreadsheet },
  { id: 'pcap', label: 'PCAP Analyzer', icon: Network },
  { id: 'shap', label: 'SHAP Explainability', icon: Sparkles },
  { id: 'dataset', label: 'Dataset & Model', icon: Database },
  { id: 'replay', label: 'Traffic Replay', icon: PlayCircle },
]

export function Layout({ activePage, onNavigate, health, children }) {
  const [mobileOpen, setMobileOpen] = useState(false)

  const sidebarContent = (
    <div className="flex flex-col h-full">
      <div className="px-5 py-5 border-b border-slate-800/80">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-lg bg-cyan-500/15 border border-cyan-400/30 text-cyan-400">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-wide text-slate-100">
              CEP
            </div>
            <div className="text-[11px] text-slate-400 leading-tight">
              Cybersecurity Event Prediction
            </div>
          </div>
        </div>
      </div>

      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          const active = activePage === item.id
          return (
            <button
              key={item.id}
              onClick={() => {
                onNavigate(item.id)
                setMobileOpen(false)
              }}
              className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition cursor-pointer ${
                active
                  ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/30'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
              }`}
            >
              <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : 'text-slate-500'}`} />
              <span>{item.label}</span>
            </button>
          )
        })}
      </nav>

      <div className="p-4 border-t border-slate-800/80">
        <div className="rounded-lg bg-slate-900/90 border border-slate-800 p-3 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400">Model Engine</span>
            <span
              className={`inline-flex items-center gap-1.5 font-medium ${
                health?.model_loaded ? 'text-emerald-400' : 'text-amber-400'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  health?.model_loaded ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              {health?.model_loaded ? 'Online' : 'Connecting'}
            </span>
          </div>
          <div className="text-[11px] text-slate-400 font-mono truncate">
            rf_final_top_10.joblib
          </div>
          <div className="text-[11px] text-slate-500">
            CIC-DDoS2019 • 10 Features
          </div>
        </div>
      </div>
    </div>
  )

  return (
    <div className="min-h-screen flex bg-[#060b14] text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 bg-[#080f1d] border-r border-slate-800/80 sticky top-0 h-screen">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative w-64 bg-[#080f1d] border-r border-slate-800 h-full z-10">
            <button
              onClick={() => setMobileOpen(false)}
              className="absolute top-4 right-3 p-1.5 text-slate-400 hover:text-white"
            >
              <X className="w-5 h-5" />
            </button>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="lg:hidden flex items-center justify-between px-4 py-3 bg-[#080f1d] border-b border-slate-800/80 sticky top-0 z-30">
          <div className="flex items-center gap-2.5">
            <ShieldCheck className="w-5 h-5 text-cyan-400" />
            <span className="font-semibold text-sm">CEP — NIDS Dashboard</span>
          </div>
          <button
            onClick={() => setMobileOpen(true)}
            className="p-1.5 rounded-lg border border-slate-700 text-slate-300"
          >
            <Menu className="w-5 h-5" />
          </button>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  )
}
