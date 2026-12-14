import React, { useEffect, useState } from 'react'
import { Sparkles, Play, ArrowUpRight, ArrowDownRight, Info } from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ScatterChart,
  Scatter,
  ZAxis,
} from 'recharts'
import { cepApi, extractErrorMessage } from '../api/client'
import { ErrorState, LoadingState } from '../components/StateViews'

const DEFAULT_SAMPLE_FLOW = {
  'URG Flag Count': 0,
  'Bwd Packets/s': 0,
  'Packet Length Min': 1472,
  'Bwd Packet Length Max': 0,
  'Bwd Packet Length Mean': 0,
  'Avg Bwd Segment Size': 0,
  'Bwd Packets Length Total': 0,
  'Init Bwd Win Bytes': -1,
  'Fwd Packet Length Min': 1472,
  'Subflow Bwd Bytes': 0,
}

export function ShapExplainabilityPage({ selectedFlow, selectedFlowLabel }) {
  const [globalData, setGlobalData] = useState(null)
  const [globalLoading, setGlobalLoading] = useState(true)
  const [globalError, setGlobalError] = useState(null)

  const [flowInput, setFlowInput] = useState(selectedFlow || DEFAULT_SAMPLE_FLOW)
  const [flowLabel, setFlowLabel] = useState(selectedFlowLabel || 'Sample DDoS Flow (DrDoS_DNS)')
  const [localResult, setLocalResult] = useState(null)
  const [localLoading, setLocalLoading] = useState(false)
  const [localError, setLocalError] = useState(null)

  const loadGlobal = async () => {
    setGlobalLoading(true)
    setGlobalError(null)
    try {
      const data = await cepApi.getGlobalShap(200)
      setGlobalData(data)
    } catch (err) {
      setGlobalError(extractErrorMessage(err))
    } finally {
      setGlobalLoading(false)
    }
  }

  const runLocalExplain = async (featuresObj) => {
    setLocalLoading(true)
    setLocalError(null)
    try {
      const numericFeatures = {}
      Object.entries(featuresObj).forEach(([k, v]) => {
        numericFeatures[k] = Number(v) || 0
      })
      const data = await cepApi.explainLocal(numericFeatures)
      setLocalResult(data)
    } catch (err) {
      setLocalError(extractErrorMessage(err))
    } finally {
      setLocalLoading(false)
    }
  }

  useEffect(() => {
    loadGlobal()
  }, [])

  useEffect(() => {
    if (selectedFlow) {
      setFlowInput(selectedFlow)
      setFlowLabel(selectedFlowLabel || 'Selected Traffic Flow')
      runLocalExplain(selectedFlow)
    } else {
      runLocalExplain(DEFAULT_SAMPLE_FLOW)
    }
  }, [selectedFlow, selectedFlowLabel])

  const summaryScatterPoints = React.useMemo(() => {
    if (!globalData?.summary_plot) return []
    const pts = []
    globalData.summary_plot.forEach((featObj, idx) => {
      const yBase = globalData.summary_plot.length - idx
      featObj.points.slice(0, 80).forEach((p, pIdx) => {
        const jitter = ((pIdx % 7) - 3) * 0.06
        pts.push({
          x: p.shap_value,
          y: yBase + jitter,
          feature: featObj.feature,
          value: p.feature_value,
          norm: p.normalized_value,
        })
      })
    })
    return pts
  }, [globalData])

  const yTickLabels = React.useMemo(() => {
    if (!globalData?.summary_plot) return {}
    const map = {}
    globalData.summary_plot.forEach((f, idx) => {
      map[globalData.summary_plot.length - idx] = f.feature
    })
    return map
  }, [globalData])

  const waterfallData = React.useMemo(() => {
    if (!localResult) return []
    return localResult.contributions.map((c) => ({
      feature: `${c.feature} (${c.value})`,
      shortFeature: c.feature,
      shap: +c.shap_value.toFixed(5),
      value: c.value,
      direction: c.direction,
    }))
  }, [localResult])

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-50">
          SHAP Explainability (TreeExplainer)
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Genuine Shapley additive explanations computed directly from <code className="text-cyan-300">rf_final_top_10.joblib</code> for global feature behavior and individual flow predictions.
        </p>
      </div>

      {/* SECTION 1: GLOBAL EXPLAINABILITY */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-semibold text-slate-100 flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-cyan-400" />
            Global Feature Explainability
          </h2>
          {globalData && (
            <span className="text-xs text-slate-400 font-mono">
              Stratified sample: {globalData.sample_size} flows ({globalData.sample_composition.benign} Benign / {globalData.sample_composition.malicious} Malicious)
            </span>
          )}
        </div>

        {globalLoading && <LoadingState message="Computing global SHAP values via TreeExplainer..." />}
        {globalError && <ErrorState title="Global SHAP Error" message={globalError} onRetry={loadGlobal} />}

        {globalData && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Global Mean |SHAP| Bar Chart */}
            <div className="soc-card rounded-xl p-5">
              <h3 className="text-sm font-semibold text-slate-100">
                Global SHAP Feature Importance (Mean |SHAP|)
              </h3>
              <p className="text-xs text-slate-400 mt-0.5 mb-4">
                Average magnitude of impact on Malicious (Class 1) probability
              </p>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={globalData.feature_importance} layout="vertical" margin={{ left: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      width={155}
                      stroke="#cbd5e1"
                      fontSize={11}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#1e293b',
                        borderRadius: '8px',
                        fontSize: '12px',
                      }}
                      formatter={(v) => [Number(v).toFixed(4), 'Mean |SHAP|']}
                    />
                    <Bar dataKey="mean_abs_shap" fill="#22d3ee" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Global SHAP Summary Beeswarm Plot */}
            <div className="soc-card rounded-xl p-5">
              <div className="flex items-center justify-between mb-1">
                <h3 className="text-sm font-semibold text-slate-100">
                  SHAP Summary Plot (Impact Distribution)
                </h3>
                <div className="flex items-center gap-2 text-[10px] text-slate-400">
                  <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-cyan-400" /> Low Value</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-rose-500" /> High Value</span>
                </div>
              </div>
              <p className="text-xs text-slate-400 mb-4">
                SHAP &lt; 0 pushes toward Benign • SHAP &gt; 0 pushes toward Malicious
              </p>
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ left: 25, right: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      type="number"
                      dataKey="x"
                      name="SHAP value"
                      stroke="#94a3b8"
                      fontSize={11}
                    />
                    <YAxis
                      type="number"
                      dataKey="y"
                      domain={[0.5, 10.5]}
                      ticks={[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}
                      tickFormatter={(v) => yTickLabels[v] || ''}
                      width={150}
                      stroke="#cbd5e1"
                      fontSize={10}
                    />
                    <ZAxis range={[22, 22]} />
                    <ReferenceLine x={0} stroke="#64748b" strokeDasharray="3 3" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f172a',
                        borderColor: '#1e293b',
                        borderRadius: '8px',
                        fontSize: '12px',
                      }}
                      content={({ active, payload }) => {
                        if (!active || !payload?.length) return null
                        const d = payload[0].payload
                        return (
                          <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-700 text-xs space-y-1">
                            <div className="font-semibold text-cyan-300">{d.feature}</div>
                            <div className="font-mono text-slate-300">Feature Value: {d.value}</div>
                            <div className="font-mono text-slate-200">
                              SHAP Impact: {d.x >= 0 ? `+${d.x.toFixed(4)}` : d.x.toFixed(4)}
                            </div>
                          </div>
                        )
                      }}
                    />
                    <Scatter data={summaryScatterPoints}>
                      {summaryScatterPoints.map((pt, i) => (
                        <Cell
                          key={i}
                          fill={pt.norm > 0.5 ? '#f43f5e' : pt.norm > 0.15 ? '#a855f7' : '#22d3ee'}
                          fillOpacity={0.75}
                        />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* SECTION 2: LOCAL EXPLAINABILITY */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h2 className="text-lg font-semibold text-slate-100">
              Individual Flow Explanation (Waterfall & Narrative)
            </h2>
            <p className="text-xs text-slate-400">
              Active Flow: <span className="text-cyan-300 font-medium">{flowLabel}</span>
            </p>
          </div>
          <button
            onClick={() => runLocalExplain(flowInput)}
            disabled={localLoading}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 border border-cyan-500/30 text-xs font-medium cursor-pointer transition self-start"
          >
            <Play className="w-3.5 h-3.5" />
            {localLoading ? 'Computing SHAP...' : 'Run Local SHAP Explanation'}
          </button>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Interactive Feature Values Editor */}
          <div className="soc-card rounded-xl p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Flow Feature Vector (10 Inputs)
            </h3>
            <p className="text-[11px] text-slate-400">
              Inspect or adjust any Top-10 feature value to see live SHAP attribution updates.
            </p>
            <div className="space-y-2.5 max-h-[430px] overflow-y-auto pr-1">
              {Object.keys(DEFAULT_SAMPLE_FLOW).map((feat) => (
                <div key={feat} className="flex items-center justify-between gap-2">
                  <label className="text-xs text-slate-300 font-mono truncate" title={feat}>
                    {feat}
                  </label>
                  <input
                    type="number"
                    step="any"
                    value={flowInput[feat] ?? 0}
                    onChange={(e) =>
                      setFlowInput((prev) => ({ ...prev, [feat]: e.target.value }))
                    }
                    className="w-28 px-2.5 py-1 rounded bg-slate-900 border border-slate-700 text-xs font-mono text-slate-100 text-right focus:outline-none focus:border-cyan-500"
                  />
                </div>
              ))}
            </div>
          </div>

          {/* Local SHAP Waterfall & Narrative */}
          <div className="lg:col-span-2 space-y-4">
            {localError && <ErrorState title="Local SHAP Error" message={localError} />}
            {localResult && (
              <>
                {/* Prediction Header */}
                <div className="soc-card rounded-xl p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
                  <div>
                    <div className="text-xs uppercase tracking-wider text-slate-400">
                      Model Prediction
                    </div>
                    <div className="mt-1 flex items-center gap-3">
                      <span
                        className={`px-3 py-1 rounded-full text-sm font-semibold ${
                          localResult.predicted_class === 1
                            ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40'
                            : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                        }`}
                      >
                        {localResult.predicted_label}
                      </span>
                      <span className="text-sm font-mono text-slate-200">
                        P(Malicious) = {(localResult.probability_malicious * 100).toFixed(2)}%
                      </span>
                    </div>
                  </div>
                  <div className="text-xs font-mono text-slate-400 space-y-0.5 sm:text-right">
                    <div>Base Value E[f(X)]: {localResult.base_value.toFixed(4)}</div>
                    <div>Output f(x): {localResult.output_value.toFixed(4)}</div>
                  </div>
                </div>

                {/* Plain-language narrative */}
                <div className="rounded-xl p-4 bg-cyan-950/25 border border-cyan-500/25 space-y-1.5">
                  <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
                    <Info className="w-4 h-4" />
                    Human-Readable SHAP Explanation
                  </div>
                  <ul className="space-y-1 text-xs text-slate-200 list-disc list-inside">
                    {localResult.narrative.map((line, i) => (
                      <li key={i}>{line}</li>
                    ))}
                  </ul>
                </div>

                {/* Waterfall Bar Chart */}
                <div className="soc-card rounded-xl p-5">
                  <h3 className="text-sm font-semibold text-slate-100">
                    SHAP Feature Contributions (Waterfall)
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5 mb-4">
                    Positive values (rose) push probability toward Malicious; negative values (emerald) push toward Benign.
                  </p>
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={waterfallData} layout="vertical" margin={{ left: 25 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                        <YAxis
                          type="category"
                          dataKey="shortFeature"
                          width={155}
                          stroke="#cbd5e1"
                          fontSize={11}
                        />
                        <ReferenceLine x={0} stroke="#64748b" />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0f172a',
                            borderColor: '#1e293b',
                            borderRadius: '8px',
                            fontSize: '12px',
                          }}
                          formatter={(val) => [
                            `${val >= 0 ? '+' : ''}${Number(val).toFixed(5)}`,
                            'SHAP Contribution',
                          ]}
                        />
                        <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
                          {waterfallData.map((entry) => (
                            <Cell
                              key={entry.shortFeature}
                              fill={entry.shap >= 0 ? '#f43f5e' : '#10b981'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Contribution Table */}
                <div className="soc-card rounded-xl p-4 overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="text-slate-400 border-b border-slate-800">
                      <tr>
                        <th className="py-2 px-3">Feature</th>
                        <th className="py-2 px-3">Flow Value</th>
                        <th className="py-2 px-3">SHAP Value</th>
                        <th className="py-2 px-3">Direction</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono">
                      {localResult.contributions.map((c) => (
                        <tr key={c.feature}>
                          <td className="py-2 px-3 text-slate-200">{c.feature}</td>
                          <td className="py-2 px-3 text-slate-300">{c.value}</td>
                          <td
                            className={`py-2 px-3 ${
                              c.shap_value >= 0 ? 'text-rose-400' : 'text-emerald-400'
                            }`}
                          >
                            {c.shap_value >= 0 ? `+${c.shap_value.toFixed(5)}` : c.shap_value.toFixed(5)}
                          </td>
                          <td className="py-2 px-3">
                            {c.direction === 'toward_malicious' ? (
                              <span className="inline-flex items-center gap-1 text-rose-300">
                                <ArrowUpRight className="w-3.5 h-3.5" /> Toward Malicious
                              </span>
                            ) : c.direction === 'toward_benign' ? (
                              <span className="inline-flex items-center gap-1 text-emerald-300">
                                <ArrowDownRight className="w-3.5 h-3.5" /> Toward Benign
                              </span>
                            ) : (
                              <span className="text-slate-500">Neutral</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  )
}
