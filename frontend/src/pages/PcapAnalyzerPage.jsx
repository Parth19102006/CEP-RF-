import React, { useEffect, useState } from 'react'
import {
  Network,
  UploadCloud,
  Download,
  CheckCircle2,
  AlertTriangle,
  ShieldAlert,
  Sparkles,
  Info,
} from 'lucide-react'
import { cepApi, extractErrorMessage } from '../api/client'
import { StatCard } from '../components/StatCard'
import { EmptyState, ErrorState, LoadingState } from '../components/StateViews'

function formatBytes(bytes) {
  if (!bytes) return '0 B'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function PcapAnalyzerPage({ onExplainFlow }) {
  const [uploading, setUploading] = useState(false)
  const [job, setJob] = useState(null)
  const [error, setError] = useState(null)

  const handleUpload = async (file) => {
    if (!file) return
    setUploading(true)
    setError(null)
    setJob(null)
    try {
      const created = await cepApi.uploadPcap(file)
      setJob(created)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setUploading(false)
    }
  }

  useEffect(() => {
    if (!job?.job_id) return
    if (job.status === 'completed' || job.status === 'failed') return

    const timer = setInterval(async () => {
      try {
        const updated = await cepApi.getPcapStatus(job.job_id)
        setJob(updated)
      } catch (err) {
        setError(extractErrorMessage(err))
        clearInterval(timer)
      }
    }, 500)

    return () => clearInterval(timer)
  }, [job?.job_id, job?.status])

  const isPolling = job && (job.status === 'queued' || job.status === 'processing')

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-50">
          PCAP / PCAPNG Analyzer
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Offline packet capture parsing, bidirectional 5-tuple flow grouping, CIC-DDoS2019 feature compatibility validation, and gated inference.
        </p>
      </div>

      {/* Offline Scope Notice */}
      <div className="rounded-xl px-4 py-3 bg-amber-950/30 border border-amber-500/25 flex items-start gap-3">
        <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <p className="text-xs text-slate-300 leading-relaxed">
          <span className="font-semibold text-amber-300">Offline Capture Analysis Only:</span>{' '}
          This tool parses only the uploaded <code className="text-cyan-300">.pcap</code> / <code className="text-cyan-300">.pcapng</code> file (max 25 MB / 50,000 packets) and does not monitor your live network. Predictions are blocked automatically if required Top-10 flow features cannot be reliably extracted.
        </p>
      </div>

      {/* Upload Box */}
      <div className="soc-card rounded-xl p-8 border-2 border-dashed border-slate-700/80 hover:border-cyan-500/40 transition text-center">
        <UploadCloud className="w-9 h-9 text-cyan-400 mx-auto mb-3" />
        <p className="text-sm font-medium text-slate-200">
          Select a <code className="text-cyan-300">.pcap</code> or <code className="text-cyan-300">.pcapng</code> capture file
        </p>
        <p className="text-xs text-slate-400 mt-1">
          Workflow: Upload → Scapy Parsing → Bidirectional Flows → Feature Validation → RF Prediction → SHAP
        </p>
        <label className="mt-4 inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/30 text-xs font-medium cursor-pointer transition">
          <Network className="w-4 h-4" />
          Choose PCAP / PCAPNG File
          <input
            type="file"
            accept=".pcap,.pcapng"
            className="hidden"
            onChange={(e) => handleUpload(e.target.files?.[0])}
          />
        </label>
      </div>

      {(uploading || isPolling) && (
        <LoadingState message="Parsing packets and extracting bidirectional flow features with Scapy..." />
      )}
      {error && <ErrorState title="PCAP Processing Error" message={error} />}

      {!uploading && !isPolling && !error && !job && (
        <EmptyState
          title="No packet capture uploaded"
          description="Upload a .pcap or .pcapng file to inspect packet counts, bidirectional flow extraction, CIC-DDoS2019 feature compatibility, and flow predictions."
          icon={Network}
        />
      )}

      {job && job.status === 'failed' && (
        <ErrorState
          title={`Failed to parse ${job.filename}`}
          message={(job.extraction_errors || []).join(' ')}
        />
      )}

      {job && job.status === 'completed' && (
        <div className="space-y-6">
          {/* File & Packet Stats */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard
              label="Capture File"
              value={formatBytes(job.file_size_bytes)}
              subtext={job.filename}
              icon={Network}
              accent="cyan"
            />
            <StatCard
              label="Total Packets"
              value={job.total_packets.toLocaleString()}
              subtext={`${job.parsed_packets.toLocaleString()} IP+TCP/UDP parsed • ${job.skipped_packets.toLocaleString()} skipped`}
              icon={CheckCircle2}
              accent="blue"
            />
            <StatCard
              label="Extracted Flows"
              value={job.extracted_flows.toLocaleString()}
              subtext="Bidirectional 5-tuple flows"
              icon={Network}
              accent="emerald"
            />
            <StatCard
              label="Model Predictions"
              value={job.predictions_allowed ? 'ENABLED' : 'DISABLED'}
              subtext={
                job.predictions_allowed
                  ? 'All 10 features validated'
                  : 'Pending CICFlowMeter parity'
              }
              icon={job.predictions_allowed ? CheckCircle2 : ShieldAlert}
              accent={job.predictions_allowed ? 'emerald' : 'amber'}
            />
          </div>

          {/* Extraction Errors if any */}
          {job.extraction_errors?.length > 0 && (
            <div className="rounded-xl p-4 bg-amber-950/30 border border-amber-500/30 text-xs text-amber-200 space-y-1">
              <div className="font-semibold">Extraction Warnings / Errors:</div>
              {job.extraction_errors.map((e, i) => (
                <div key={i} className="font-mono">{e}</div>
              ))}
            </div>
          )}

          {/* Compatibility Report */}
          {job.compatibility && (
            <div className="soc-card rounded-xl p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
                <div className="flex items-center gap-2">
                  {job.compatibility.compatible ? (
                    <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                  ) : (
                    <AlertTriangle className="w-5 h-5 text-rose-400" />
                  )}
                  <h2 className="text-sm font-semibold text-slate-100">
                    CIC-DDoS2019 Feature Compatibility Validation
                  </h2>
                </div>
                {job.extracted_flows > 0 && (
                  <a
                    href={cepApi.getPcapExportUrl(job.job_id)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 text-xs font-medium"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Export Flows CSV
                  </a>
                )}
              </div>

              <p className="text-xs text-slate-300 leading-relaxed">
                {job.compatibility.reason}
              </p>

              {!job.predictions_allowed && (
                <div className="rounded-lg p-3 bg-amber-950/40 border border-amber-500/30 text-xs text-amber-200 space-y-1">
                  <div className="font-semibold">
                    Model Predictions Disabled (Experimental / Pending Validation):
                  </div>
                  <p>{job.compatibility.required_processing}</p>
                </div>
              )}

              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2 px-3">Top-10 Feature</th>
                      <th className="py-2 px-3">Status</th>
                      <th className="py-2 px-3">Extraction Notes</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {job.compatibility.feature_status.map((fs) => (
                      <tr key={fs.feature}>
                        <td className="py-2 px-3 font-mono text-slate-200">{fs.feature}</td>
                        <td className="py-2 px-3">
                          <span
                            className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                              fs.status === 'extracted'
                                ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                                : fs.status === 'unavailable'
                                ? 'bg-rose-500/15 text-rose-300 border border-rose-500/30'
                                : 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                            }`}
                          >
                            {fs.status}
                          </span>
                        </td>
                        <td className="py-2 px-3 text-slate-400">{fs.notes}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Extracted Flow Features Preview (always available when flows > 0) */}
          {job.preview_features?.length > 0 && (
            <div className="soc-card rounded-xl p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-100">
                  Extracted Flow Features Preview (First {job.preview_features.length} of {job.extracted_flows} flows)
                </h2>
                <span className="text-[11px] text-amber-300 font-mono">
                  Scapy L4 Approximation • CSV Export Ready
                </span>
              </div>
              <div className="overflow-x-auto max-h-[340px]">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0c1426]">
                    <tr>
                      <th className="py-2 px-3">Flow</th>
                      <th className="py-2 px-3">Duration (s)</th>
                      <th className="py-2 px-3">Fwd/Bwd Pkts</th>
                      <th className="py-2 px-3">URG Count</th>
                      <th className="py-2 px-3">Bwd Pkts/s</th>
                      <th className="py-2 px-3">Pkt Len Min</th>
                      <th className="py-2 px-3">Bwd Len Max</th>
                      <th className="py-2 px-3">Init Bwd Win</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    {job.preview_features.map((f, idx) => (
                      <tr key={idx} className="hover:bg-slate-800/35">
                        <td className="py-2 px-3 text-slate-300 whitespace-nowrap">{f.flow_id}</td>
                        <td className="py-2 px-3 text-slate-400">{f.duration_seconds}</td>
                        <td className="py-2 px-3 text-slate-300">
                          {f.fwd_packets} / {f.bwd_packets}
                        </td>
                        <td className="py-2 px-3 text-slate-300">{f['URG Flag Count']}</td>
                        <td className="py-2 px-3 text-slate-300">{f['Bwd Packets/s'].toFixed(2)}</td>
                        <td className="py-2 px-3 text-slate-300">{f['Packet Length Min']}</td>
                        <td className="py-2 px-3 text-slate-300">{f['Bwd Packet Length Max']}</td>
                        <td className="py-2 px-3 text-slate-300">{f['Init Bwd Win Bytes']}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Prediction Results when allowed */}
          {job.predictions_allowed && job.prediction_summary && (
            <div className="soc-card rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h2 className="text-sm font-semibold text-slate-100">
                    Extracted Flow Predictions ({job.prediction_summary.total_flows} flows)
                  </h2>
                  {job.experimental_predictions && (
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/30">
                      EXPERIMENTAL (Scapy-Approximated)
                    </span>
                  )}
                </div>
                <div className="flex gap-3 text-xs font-mono">
                  <span className="text-emerald-400">
                    Benign: {job.prediction_summary.benign_flows} ({job.prediction_summary.benign_percentage.toFixed(1)}%)
                  </span>
                  <span className="text-rose-400">
                    Malicious: {job.prediction_summary.malicious_flows} ({job.prediction_summary.malicious_percentage.toFixed(1)}%)
                  </span>
                </div>
              </div>

              <div className="overflow-x-auto max-h-[380px]">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0c1426]">
                    <tr>
                      <th className="py-2 px-3">Flow</th>
                      <th className="py-2 px-3">Duration (s)</th>
                      <th className="py-2 px-3">Prediction</th>
                      <th className="py-2 px-3">Confidence</th>
                      <th className="py-2 px-3">Bwd Pkts/s</th>
                      <th className="py-2 px-3">Init Bwd Win</th>
                      <th className="py-2 px-3 text-right">Explain</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {job.predictions.map((row) => (
                      <tr key={row.row_index} className="hover:bg-slate-800/35">
                        <td className="py-2 px-3 font-mono text-slate-300">{row.flow_id}</td>
                        <td className="py-2 px-3 font-mono text-slate-400">{row.duration_seconds}</td>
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
                          {row.confidence !== null ? `${(row.confidence * 100).toFixed(1)}%` : 'N/A'}
                        </td>
                        <td className="py-2 px-3 font-mono text-slate-300">
                          {row.features['Bwd Packets/s'].toFixed(2)}
                        </td>
                        <td className="py-2 px-3 font-mono text-slate-300">
                          {row.features['Init Bwd Win Bytes']}
                        </td>
                        <td className="py-2 px-3 text-right">
                          <button
                            onClick={() => onExplainFlow(row.features, `PCAP ${row.flow_id}`)}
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
          )}
        </div>
      )}
    </div>
  )
}
