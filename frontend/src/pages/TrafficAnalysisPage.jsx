import React, { useMemo, useState } from 'react'
import {
  UploadCloud,
  Download,
  Search,
  ArrowUpDown,
  CheckCircle2,
  AlertOctagon,
  Sparkles,
  FileSpreadsheet,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from 'recharts'
import { cepApi, extractErrorMessage } from '../api/client'
import { StatCard } from '../components/StatCard'
import { EmptyState, ErrorState, LoadingState } from '../components/StateViews'

export function TrafficAnalysisPage({ onExplainFlow }) {
  const [selectedFile, setSelectedFile] = useState(null)
  const [dragActive, setDragActive] = useState(false)
  const [loading, setLoading] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  const [searchTerm, setSearchTerm] = useState('')
  const [filterClass, setFilterClass] = useState('all')
  const [sortBy, setSortBy] = useState('row_index')
  const [sortDir, setSortDir] = useState('asc')

  const handleFileSelected = async (file) => {
    if (!file) return
    setSelectedFile(file)
    setLoading(true)
    setError(null)
    try {
      const data = await cepApi.predictCsv(file)
      setResult(data)
    } catch (err) {
      setError(extractErrorMessage(err))
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setDragActive(false)
    const file = e.dataTransfer.files?.[0]
    if (file) handleFileSelected(file)
  }

  const handleExportCsv = async () => {
    if (!selectedFile) return
    setExporting(true)
    try {
      const blob = await cepApi.exportCsvPredictions(selectedFile)
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `cep_predictions_${selectedFile.name}`
      a.click()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setExporting(false)
    }
  }

  const toggleSort = (field) => {
    if (sortBy === field) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
    } else {
      setSortBy(field)
      setSortDir('asc')
    }
  }

  const filteredPredictions = useMemo(() => {
    if (!result?.predictions) return []
    const q = searchTerm.trim().toLowerCase()
    const filtered = result.predictions.filter((row) => {
      if (filterClass === 'benign' && row.predicted_class !== 0) return false
      if (filterClass === 'malicious' && row.predicted_class !== 1) return false
      if (!q) return true
      return (
        String(row.row_index).includes(q) ||
        row.predicted_label.toLowerCase().includes(q) ||
        (row.ground_truth_label && row.ground_truth_label.toLowerCase().includes(q))
      )
    })

    return [...filtered].sort((a, b) => {
      const mul = sortDir === 'asc' ? 1 : -1
      if (sortBy === 'confidence') {
        return ((a.confidence ?? 0) - (b.confidence ?? 0)) * mul
      }
      if (sortBy === 'predicted_class') {
        return (a.predicted_class - b.predicted_class) * mul
      }
      return (a.row_index - b.row_index) * mul
    })
  }, [result, searchTerm, filterClass, sortBy, sortDir])

  const distChartData = result?.summary
    ? [
        { name: 'Benign', count: result.summary.benign_flows, fill: '#10b981' },
        { name: 'Malicious (DDoS)', count: result.summary.malicious_flows, fill: '#f43f5e' },
      ]
    : []

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-50">
            Traffic Analysis (CSV Batch Inference)
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload CIC-DDoS2019-compatible flow CSVs. Validation, training-median imputation, and Top-10 RF inference run on the backend.
          </p>
        </div>
        <a
          href={cepApi.getSampleCsvUrl(40)}
          download="cicddos2019_top10_sample.csv"
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition self-start"
        >
          <Download className="w-3.5 h-3.5 text-cyan-400" />
          Download Sample CSV (40 flows)
        </a>
      </div>

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragActive(true)
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={handleDrop}
        className={`soc-card rounded-xl p-8 border-2 border-dashed transition text-center ${
          dragActive
            ? 'border-cyan-400 bg-cyan-500/10'
            : 'border-slate-700/80 hover:border-cyan-500/40'
        }`}
      >
        <UploadCloud className="w-9 h-9 text-cyan-400 mx-auto mb-3" />
        <p className="text-sm font-medium text-slate-200">
          Drag and drop a network flow CSV file here, or select a file
        </p>
        <p className="text-xs text-slate-400 mt-1">
          Requires the exact 10 Top-10 features (up to 50,000 rows / 50 MB).
        </p>
        <label className="mt-4 inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/30 text-xs font-medium cursor-pointer transition">
          <FileSpreadsheet className="w-4 h-4" />
          {selectedFile ? `Selected: ${selectedFile.name}` : 'Choose CSV File'}
          <input
            type="file"
            accept=".csv"
            className="hidden"
            onChange={(e) => handleFileSelected(e.target.files?.[0])}
          />
        </label>
      </div>

      {loading && <LoadingState message="Validating CSV schema and running Top-10 Random Forest predictions..." />}
      {error && <ErrorState title="CSV Processing Error" message={error} />}

      {!loading && !error && !result && (
        <EmptyState
          title="No CSV uploaded yet"
          description="Upload a flow CSV file or download the 40-flow CIC-DDoS2019 sample CSV above to inspect validation, batch predictions, and SHAP explanations."
          icon={FileSpreadsheet}
        />
      )}

      {result && (
        <div className="space-y-6">
          {/* Validation Status Card */}
          <div
            className={`rounded-xl p-4 border flex flex-col gap-3 ${
              result.validation.valid
                ? 'bg-emerald-950/25 border-emerald-500/30'
                : 'bg-rose-950/30 border-rose-500/35'
            }`}
          >
            <div className="flex items-start gap-3">
              {result.validation.valid ? (
                <CheckCircle2 className="w-5 h-5 text-emerald-400 shrink-0 mt-0.5" />
              ) : (
                <AlertOctagon className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
              )}
              <div className="flex-1">
                <div className="text-sm font-semibold text-slate-100">
                  {result.validation.valid ? 'Schema Validation Passed' : 'Schema Validation Failed'}
                </div>
                <p className="text-xs text-slate-300 mt-0.5">{result.validation.message}</p>
              </div>
            </div>

            {result.validation.missing_features.length > 0 && (
              <div className="text-xs bg-rose-950/50 border border-rose-500/30 rounded-lg p-3">
                <span className="font-semibold text-rose-300">Missing Required Features: </span>
                <span className="font-mono text-rose-200">
                  {result.validation.missing_features.join(', ')}
                </span>
              </div>
            )}

            <div className="text-xs text-slate-400">
              <span className="font-medium text-slate-300">Detected Columns ({result.validation.detected_columns.length}): </span>
              <span className="font-mono">{result.validation.detected_columns.join(', ')}</span>
            </div>
          </div>

          {/* Preview Uploaded Records */}
          {result.preview_rows?.length > 0 && (
            <div className="soc-card rounded-xl p-4">
              <h2 className="text-sm font-semibold text-slate-100 mb-3">
                Uploaded CSV Preview (First {result.preview_rows.length} of {result.total_uploaded_rows.toLocaleString()} rows)
              </h2>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      {Object.keys(result.preview_rows[0]).slice(0, 8).map((col) => (
                        <th key={col} className="py-2 px-2.5 font-medium whitespace-nowrap">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono">
                    {result.preview_rows.slice(0, 5).map((r, i) => (
                      <tr key={i} className="hover:bg-slate-800/30">
                        {Object.keys(result.preview_rows[0]).slice(0, 8).map((col) => (
                          <td key={col} className="py-1.5 px-2.5 text-slate-300 whitespace-nowrap">
                            {r[col] === null || r[col] === undefined ? 'NaN' : String(r[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Summary & Chart when valid */}
          {result.validation.valid && result.summary && (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <StatCard
                  label="Total Processed Flows"
                  value={result.summary.total_flows.toLocaleString()}
                  subtext={`${result.summary.imputed_cells} cells imputed w/ training medians`}
                  icon={FileSpreadsheet}
                  accent="cyan"
                />
                <StatCard
                  label="Benign Flows (Predicted)"
                  value={result.summary.benign_flows.toLocaleString()}
                  subtext={`${result.summary.benign_percentage.toFixed(2)}% of uploaded traffic`}
                  icon={ShieldCheck}
                  accent="emerald"
                />
                <StatCard
                  label="Malicious Flows (Predicted)"
                  value={result.summary.malicious_flows.toLocaleString()}
                  subtext={`${result.summary.malicious_percentage.toFixed(2)}% of uploaded traffic`}
                  icon={ShieldAlert}
                  accent="rose"
                />
                <div className="soc-card rounded-xl p-4 flex flex-col justify-between">
                  <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
                    Export Results
                  </span>
                  <button
                    onClick={handleExportCsv}
                    disabled={exporting}
                    className="mt-2 w-full inline-flex items-center justify-center gap-2 px-3 py-2.5 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/30 text-xs font-medium transition cursor-pointer disabled:opacity-50"
                  >
                    <Download className="w-4 h-4" />
                    {exporting ? 'Preparing CSV...' : 'Download Predictions CSV'}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div className="soc-card rounded-xl p-5">
                  <h2 className="text-sm font-semibold text-slate-100 mb-3">
                    Prediction Distribution
                  </h2>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={distChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                        <YAxis stroke="#94a3b8" fontSize={11} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0f172a',
                            borderColor: '#1e293b',
                            borderRadius: '8px',
                            fontSize: '12px',
                          }}
                        />
                        <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                          {distChartData.map((d) => (
                            <Cell key={d.name} fill={d.fill} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Optional Ground-Truth Evaluation View */}
                {result.evaluation ? (
                  <div className="soc-card rounded-xl p-5">
                    <div className="flex items-center justify-between mb-3">
                      <h2 className="text-sm font-semibold text-slate-100">
                        Optional Ground-Truth Evaluation
                      </h2>
                      <span className="text-[11px] px-2 py-0.5 rounded bg-blue-500/15 text-blue-300 border border-blue-500/30">
                        Labels Detected ({result.evaluation.evaluated_rows} rows)
                      </span>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                      <div className="soc-card-subtle rounded-lg p-3">
                        <div className="text-[11px] text-slate-400">Accuracy</div>
                        <div className="text-lg font-mono font-semibold text-cyan-300">
                          {(result.evaluation.accuracy * 100).toFixed(2)}%
                        </div>
                      </div>
                      <div className="soc-card-subtle rounded-lg p-3">
                        <div className="text-[11px] text-slate-400">Precision</div>
                        <div className="text-lg font-mono font-semibold text-emerald-300">
                          {(result.evaluation.precision * 100).toFixed(2)}%
                        </div>
                      </div>
                      <div className="soc-card-subtle rounded-lg p-3">
                        <div className="text-[11px] text-slate-400">Recall</div>
                        <div className="text-lg font-mono font-semibold text-blue-300">
                          {(result.evaluation.recall * 100).toFixed(2)}%
                        </div>
                      </div>
                      <div className="soc-card-subtle rounded-lg p-3">
                        <div className="text-[11px] text-slate-400">F1-Score</div>
                        <div className="text-lg font-mono font-semibold text-indigo-300">
                          {(result.evaluation.f1_score * 100).toFixed(2)}%
                        </div>
                      </div>
                    </div>
                    <div className="mt-3 text-xs text-slate-400 font-mono">
                      TN: {result.evaluation.confusion_matrix.tn} • FP: {result.evaluation.confusion_matrix.fp} • FN: {result.evaluation.confusion_matrix.fn} • TP: {result.evaluation.confusion_matrix.tp}
                    </div>
                  </div>
                ) : (
                  <div className="soc-card rounded-xl p-5 flex items-center justify-center text-xs text-slate-400">
                    No ground-truth <code className="mx-1 text-slate-300">Label</code> column present in CSV; showing inference predictions only.
                  </div>
                )}
              </div>

              {/* Searchable & Sortable Prediction Table */}
              <div className="soc-card rounded-xl p-5 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      Flow Predictions ({filteredPredictions.length.toLocaleString()} shown)
                    </h2>
                    {result.truncated_for_display && (
                      <p className="text-[11px] text-amber-400">
                        Displaying first 1,000 rows in UI; download CSV for all {result.total_uploaded_rows.toLocaleString()} rows.
                      </p>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="relative">
                      <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
                      <input
                        type="text"
                        value={searchTerm}
                        onChange={(e) => setSearchTerm(e.target.value)}
                        placeholder="Search row or label..."
                        className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
                      />
                    </div>
                    <select
                      value={filterClass}
                      onChange={(e) => setFilterClass(e.target.value)}
                      className="px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700 text-xs text-slate-200"
                    >
                      <option value="all">All Classes</option>
                      <option value="benign">Benign Only</option>
                      <option value="malicious">Malicious Only</option>
                    </select>
                  </div>
                </div>

                <div className="overflow-x-auto max-h-[420px]">
                  <table className="w-full text-xs text-left">
                    <thead className="text-slate-400 border-b border-slate-800 sticky top-0 bg-[#0c1426]">
                      <tr>
                        <th className="py-2.5 px-3">
                          <button onClick={() => toggleSort('row_index')} className="inline-flex items-center gap-1 hover:text-slate-200 cursor-pointer">
                            Row # <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-2.5 px-3">
                          <button onClick={() => toggleSort('predicted_class')} className="inline-flex items-center gap-1 hover:text-slate-200 cursor-pointer">
                            Prediction <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-2.5 px-3">
                          <button onClick={() => toggleSort('confidence')} className="inline-flex items-center gap-1 hover:text-slate-200 cursor-pointer">
                            Confidence <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-2.5 px-3">URG Flags</th>
                        <th className="py-2.5 px-3">Bwd Packets/s</th>
                        <th className="py-2.5 px-3">Pkt Len Min</th>
                        <th className="py-2.5 px-3">Init Bwd Win</th>
                        {result.validation.has_ground_truth_labels && (
                          <th className="py-2.5 px-3">Ground Truth</th>
                        )}
                        <th className="py-2.5 px-3 text-right">Explain</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {filteredPredictions.slice(0, 200).map((row) => (
                        <tr key={row.row_index} className="hover:bg-slate-800/35">
                          <td className="py-2 px-3 font-mono text-slate-400">
                            #{row.row_index}
                          </td>
                          <td className="py-2 px-3">
                            <span
                              className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium ${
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
                            {row.features['URG Flag Count']}
                          </td>
                          <td className="py-2 px-3 font-mono text-slate-300">
                            {row.features['Bwd Packets/s'].toFixed(2)}
                          </td>
                          <td className="py-2 px-3 font-mono text-slate-300">
                            {row.features['Packet Length Min']}
                          </td>
                          <td className="py-2 px-3 font-mono text-slate-300">
                            {row.features['Init Bwd Win Bytes']}
                          </td>
                          {result.validation.has_ground_truth_labels && (
                            <td className="py-2 px-3 text-slate-300 font-mono">
                              {row.ground_truth_label ?? '—'}
                            </td>
                          )}
                          <td className="py-2 px-3 text-right">
                            <button
                              onClick={() => onExplainFlow(row.features, `CSV Row #${row.row_index}`)}
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 text-[11px] font-medium cursor-pointer transition"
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
            </>
          )}
        </div>
      )}
    </div>
  )
}
