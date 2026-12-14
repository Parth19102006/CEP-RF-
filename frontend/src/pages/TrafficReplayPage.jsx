import React, { useEffect, useState } from 'react'
import {
  Play,
  Pause,
  Square,
  RotateCcw,
  Activity,
  ShieldCheck,
  ShieldAlert,
  Sparkles,
  Info,
} from 'lucide-react'
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from 'recharts'
import { cepApi, extractErrorMessage } from '../api/client'
import { StatCard } from '../components/StatCard'
import { ErrorState } from '../components/StateViews'

export function TrafficReplayPage({ onExplainFlow }) {
  const [replay, setReplay] = useState(null)
  const [speed, setSpeed] = useState(20)
  const [maxFlows, setMaxFlows] = useState(500)
  const [error, setError] = useState(null)

  const fetchStatus = async () => {
    try {
      const data = await cepApi.getReplayStatus()
      setReplay(data)
    } catch (err) {
      setError(extractErrorMessage(err))
    }
  }

  useEffect(() => {
    fetchStatus()
  }, [])

  useEffect(() => {
    if (!replay || replay.status !== 'running') return
    const timer = setInterval(fetchStatus, 450)
    return () => clearInterval(timer)
  }, [replay?.status])

  const handleStart = async () => {
    setError(null)
    try {
      const data = await cepApi.startReplay({
        speed_flows_per_sec: speed,
        batch_size: 5,
        max_flows: maxFlows,
      })
      setReplay(data)
    } catch (err) {
      setError(extractErrorMessage(err))
    }
  }

  const handlePause = async () => {
    try {
      setReplay(await cepApi.pauseReplay())
    } catch (err) {
      setError(extractErrorMessage(err))
    }
  }

  const handleResume = async () => {
    try {
      setReplay(await cepApi.resumeReplay())
    } catch (err) {
      setError(extractErrorMessage(err))
    }
  }

  const handleStop = async () => {
    try {
      setReplay(await cepApi.stopReplay())
    } catch (err) {
      setError(extractErrorMessage(err))
    }
  }

  const status = replay?.status || 'idle'

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-2xl font-bold tracking-tight text-slate-50">
              Traffic Replay
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/30">
              SIMULATION / DATASET REPLAY
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Progressively replays real held-out CIC-DDoS2019 test records through the Top-10 Random Forest model.
          </p>
        </div>
      </div>

      {/* Explicit Simulation Notice */}
      <div className="rounded-xl px-4 py-3 bg-amber-950/30 border border-amber-500/25 flex items-start gap-3">
        <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <p className="text-xs text-slate-300 leading-relaxed">
          <span className="font-semibold text-amber-300">SIMULATION / DATASET REPLAY:</span>{' '}
          This interface streams real recorded flows from <code className="text-cyan-300">data/processed/phase3/test.parquet</code> to demonstrate progressive inference. It does not capture or monitor live network traffic.
        </p>
      </div>

      {error && <ErrorState title="Replay Error" message={error} />}

      {/* Controls */}
      <div className="soc-card rounded-xl p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={handleStart}
            disabled={status === 'running'}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/30 text-xs font-medium cursor-pointer disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5" />
            {status === 'completed' || status === 'stopped' ? 'Restart Simulation' : 'Start Simulation'}
          </button>

          {status === 'running' && (
            <button
              onClick={handlePause}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-amber-500/20 hover:bg-amber-500/30 text-amber-200 border border-amber-500/30 text-xs font-medium cursor-pointer"
            >
              <Pause className="w-3.5 h-3.5" />
              Pause
            </button>
          )}

          {status === 'paused' && (
            <button
              onClick={handleResume}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 border border-emerald-500/30 text-xs font-medium cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Resume
            </button>
          )}

          <button
            onClick={handleStop}
            disabled={status === 'idle' || status === 'stopped' || status === 'completed'}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-rose-200 border border-rose-500/30 text-xs font-medium cursor-pointer disabled:opacity-40"
          >
            <Square className="w-3.5 h-3.5" />
            Stop
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-6 text-xs">
          <div className="flex items-center gap-3">
            <span className="text-slate-400">Speed:</span>
            <input
              type="range"
              min="5"
              max="100"
              step="5"
              value={speed}
              onChange={(e) => setSpeed(Number(e.target.value))}
              className="accent-cyan-400"
            />
            <span className="font-mono text-cyan-300 w-20">{speed} flows/s</span>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-slate-400">Max Flows:</span>
            <select
              value={maxFlows}
              onChange={(e) => setMaxFlows(Number(e.target.value))}
              className="px-2 py-1 rounded bg-slate-900 border border-slate-700 text-xs font-mono text-slate-200"
            >
              <option value={100}>100</option>
              <option value={250}>250</option>
              <option value={500}>500</option>
              <option value={1000}>1000</option>
            </select>
          </div>
        </div>
      </div>

      {/* Counters */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <StatCard
          label="Processed Flows"
          value={(replay?.processed_count || 0).toLocaleString()}
          subtext={`Status: ${status.toUpperCase()} (Target: ${replay?.max_flows || maxFlows})`}
          icon={Activity}
          accent="cyan"
        />
        <StatCard
          label="Benign Flows (Predicted)"
          value={(replay?.benign_count || 0).toLocaleString()}
          subtext="Class 0 predictions"
          icon={ShieldCheck}
          accent="emerald"
        />
        <StatCard
          label="Malicious Flows (Predicted)"
          value={(replay?.malicious_count || 0).toLocaleString()}
          subtext="Class 1 (DDoS) predictions"
          icon={ShieldAlert}
          accent="rose"
        />
      </div>

      {/* Live Chart */}
      <div className="soc-card rounded-xl p-5">
        <h2 className="text-sm font-semibold text-slate-100 mb-1">
          Cumulative Replay Prediction Stream
        </h2>
        <p className="text-xs text-slate-400 mb-4">
          Updating progressively as CIC-DDoS2019 test records are classified
        </p>
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={replay?.timeline || []}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="processed_total" stroke="#94a3b8" fontSize={11} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#1e293b',
                  borderRadius: '8px',
                  fontSize: '12px',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '11px' }} />
              <Area
                type="monotone"
                dataKey="cumulative_malicious"
                name="Cumulative Malicious"
                stroke="#f43f5e"
                fill="#f43f5e"
                fillOpacity={0.2}
              />
              <Area
                type="monotone"
                dataKey="cumulative_benign"
                name="Cumulative Benign"
                stroke="#10b981"
                fill="#10b981"
                fillOpacity={0.2}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Scrolling Recent Predictions Table */}
      <div className="soc-card rounded-xl p-5">
        <h2 className="text-sm font-semibold text-slate-100 mb-3">
          Recent Replayed Flow Predictions (Latest 50)
        </h2>
        <div className="overflow-x-auto max-h-80">
          <table className="w-full text-xs text-left">
            <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0c1426]">
              <tr>
                <th className="py-2 px-3">Seq #</th>
                <th className="py-2 px-3">Predicted Class</th>
                <th className="py-2 px-3">Confidence</th>
                <th className="py-2 px-3">Dataset Label</th>
                <th className="py-2 px-3">URG Flags</th>
                <th className="py-2 px-3">Bwd Pkts/s</th>
                <th className="py-2 px-3 text-right">Explain</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {(replay?.recent_predictions || []).map((row) => (
                <tr key={row.flow_seq} className="hover:bg-slate-800/35">
                  <td className="py-2 px-3 font-mono text-slate-400">#{row.flow_seq}</td>
                  <td className="py-2 px-3">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                        row.predicted_class === 1
                          ? 'bg-rose-500/15 text-rose-300 border border-rose-500/30'
                          : 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                      }`}
                    >
                      {row.predicted_label}
                    </span>
                  </td>
                  <td className="py-2 px-3 font-mono text-slate-200">
                    {(row.confidence * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 px-3 font-mono text-slate-400">
                    {row.ground_truth_label}
                  </td>
                  <td className="py-2 px-3 font-mono text-slate-300">
                    {row.features['URG Flag Count']}
                  </td>
                  <td className="py-2 px-3 font-mono text-slate-300">
                    {row.features['Bwd Packets/s'].toFixed(2)}
                  </td>
                  <td className="py-2 px-3 text-right">
                    <button
                      onClick={() => onExplainFlow(row.features, `Replay Flow #${row.flow_seq} (${row.ground_truth_label})`)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 text-[11px] font-medium cursor-pointer"
                    >
                      <Sparkles className="w-3 h-3" />
                      SHAP
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
