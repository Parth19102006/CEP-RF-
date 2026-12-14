import React, { useEffect, useState } from 'react'
import { Database, Layers, Sliders, ArrowRight, CheckCircle2 } from 'lucide-react'
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  Tooltip,
  Legend,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  LineChart,
  Line,
} from 'recharts'
import { cepApi, extractErrorMessage } from '../api/client'
import { StatCard } from '../components/StatCard'
import { ErrorState, LoadingState } from '../components/StateViews'

const PIPELINE_STAGES = [
  {
    title: '1. Dataset',
    desc: '17 CIC-DDoS2019 Parquet files (431,371 flows, 18 labels) across train & test splits.',
  },
  {
    title: '2. Data Cleaning',
    desc: 'Removed 12 globally constant features and prevented leakage by dropping IDs/timestamps.',
  },
  {
    title: '3. Preprocessing',
    desc: 'Replaced ±Inf with NaN and imputed using training-only medians; no scaling needed for RF.',
  },
  {
    title: '4. Feature Selection',
    desc: 'Ranked 65 features via RF Gini importance; evaluated Top-50/40/30/20/10 & 70 random subsets.',
  },
  {
    title: '5. Hyperparameter Tuning',
    desc: '5-fold StratifiedKFold RandomizedSearchCV (20 configs, F1-refit) on training split only.',
  },
  {
    title: '6. Final Random Forest',
    desc: 'Fitted Top-10 RF (300 trees, max_depth=40, bootstrap=False) on 125,170 training flows.',
  },
  {
    title: '7. Evaluation',
    desc: 'One-time untouched evaluation on 306,201 test flows: 97.70% accuracy, 98.60% F1.',
  },
]

export function DatasetModelPage() {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [summary, setSummary] = useState(null)
  const [distribution, setDistribution] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)
  const [metrics, setMetrics] = useState(null)

  const loadAll = async () => {
    setLoading(true)
    setError(null)
    try {
      const [s, d, m, met] = await Promise.all([
        cepApi.getDatasetSummary(),
        cepApi.getDatasetDistribution(),
        cepApi.getModelInfo(),
        cepApi.getModelMetrics(),
      ])
      setSummary(s)
      setDistribution(d)
      setModelInfo(m)
      setMetrics(met)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadAll()
  }, [])

  if (loading) return <LoadingState message="Loading dataset audit and optimization reports..." />
  if (error) return <ErrorState title="Failed to load Dataset & Model page" message={error} onRetry={loadAll} />

  const classPieData = (distribution?.binary_distribution || []).map((item) => ({
    name: item.name,
    value: item.value,
    color: item.binary_target === 0 ? '#10b981' : '#f43f5e',
  }))

  const reductionData = [...(metrics?.feature_reduction_curve || [])]
    .sort((a, b) => b.feature_count - a.feature_count)
    .map((r) => ({
      name: `${r.feature_count} feat`,
      F1: +(r.f1_score * 100).toFixed(2),
      Accuracy: +(r.accuracy * 100).toFixed(2),
      PredTimeMs: +(r.prediction_time_seconds * 1000).toFixed(0),
    }))

  const hp = modelInfo.hyperparameters
  const paramEntries = [
    { key: 'n_estimators', val: String(hp.n_estimators) },
    { key: 'max_depth', val: String(hp.max_depth) },
    { key: 'min_samples_split', val: String(hp.min_samples_split) },
    { key: 'min_samples_leaf', val: String(hp.min_samples_leaf) },
    { key: 'max_features', val: String(hp.max_features) },
    { key: 'criterion', val: String(hp.criterion) },
    { key: 'bootstrap', val: String(hp.bootstrap) },
    { key: 'random_state', val: String(hp.random_state) },
  ]

  const evalM = metrics.evaluation_metrics

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-50">
          Dataset & Model Research Summary
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Verified artifacts from Phase 2 Audit, Phase 3 Preprocessing, and Phase 4 Feature Selection & Tuning.
        </p>
      </div>

      {/* SECTION A: DATASET OVERVIEW */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-slate-100 flex items-center gap-2">
          <Database className="w-4 h-4 text-cyan-400" />
          A. Dataset Overview ({summary.dataset})
        </h2>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <StatCard
            label="Total Flow Records"
            value={summary.total_flow_rows.toLocaleString()}
            subtext={`Train: ${summary.rows_processed.training.toLocaleString()} • Test: ${summary.rows_processed.testing.toLocaleString()}`}
            icon={Database}
            accent="cyan"
          />
          <StatCard
            label="Feature Reduction"
            value={`${summary.original_feature_count} → ${summary.retained_feature_count} → 10`}
            subtext={`${summary.removed_constant_feature_count} constant features removed in Phase 3`}
            icon={Layers}
            accent="blue"
          />
          <StatCard
            label="Benign Flows"
            value={summary.benign_row_count.toLocaleString()}
            subtext={`${((summary.benign_row_count / summary.total_flow_rows) * 100).toFixed(1)}% of total dataset`}
            icon={CheckCircle2}
            accent="emerald"
          />
          <StatCard
            label="Attack Flows"
            value={summary.attack_row_count.toLocaleString()}
            subtext={`${summary.unique_label_count} total classes • Majority: ${summary.majority_class}`}
            icon={Database}
            accent="rose"
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Class Distribution Donut */}
          <div className="soc-card rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-100 mb-1">
              Benign vs. Attack Distribution
            </h3>
            <p className="text-xs text-slate-400 mb-3">Combined train + test splits</p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={classPieData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={50}
                    outerRadius={80}
                    paddingAngle={2}
                  >
                    {classPieData.map((d) => (
                      <Cell key={d.name} fill={d.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#1e293b',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                    formatter={(v) => Number(v).toLocaleString()}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Attack Categories Bar Chart */}
          <div className="soc-card rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-100 mb-1">
              Attack Category Distribution
            </h3>
            <p className="text-xs text-slate-400 mb-3">Flow counts by attack family</p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={distribution.attack_categories} layout="vertical" margin={{ left: 15 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" stroke="#94a3b8" fontSize={10} />
                  <YAxis type="category" dataKey="category" width={95} stroke="#cbd5e1" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#1e293b',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                    formatter={(v) => Number(v).toLocaleString()}
                  />
                  <Bar dataKey="count" fill="#f43f5e" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Feature Reduction Performance Curve */}
          <div className="soc-card rounded-xl p-5">
            <h3 className="text-sm font-semibold text-slate-100 mb-1">
              Feature Reduction Impact
            </h3>
            <p className="text-xs text-slate-400 mb-3">F1-Score & Accuracy across Top-N subsets</p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={reductionData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[96.5, 99.5]} stroke="#94a3b8" fontSize={11} unit="%" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#1e293b',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line type="monotone" dataKey="F1" stroke="#22d3ee" strokeWidth={2} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="Accuracy" stroke="#10b981" strokeWidth={2} dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION B: MODEL DEVELOPMENT PIPELINE */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-slate-100 flex items-center gap-2">
          <Layers className="w-4 h-4 text-cyan-400" />
          B. Model Development Pipeline
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
          {PIPELINE_STAGES.map((stage, i) => (
            <div key={stage.title} className="soc-card rounded-xl p-4 relative flex flex-col justify-between">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-cyan-300">{stage.title}</span>
                  {i < PIPELINE_STAGES.length - 1 && (
                    <ArrowRight className="w-3.5 h-3.5 text-slate-600 hidden lg:block" />
                  )}
                </div>
                <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">{stage.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* SECTION C: FINAL OPTIMIZATION PARAMETERS */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-slate-100 flex items-center gap-2">
          <Sliders className="w-4 h-4 text-cyan-400" />
          C. Final Top-10 Optimization Parameters
        </h2>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
          {paramEntries.map((p) => (
            <div key={p.key} className="soc-card rounded-xl p-3.5">
              <div className="text-[11px] text-slate-400 font-mono truncate">{p.key}</div>
              <div className="text-base font-bold text-cyan-300 font-mono mt-1">{p.val}</div>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="soc-card rounded-xl p-5 space-y-2.5">
            <h3 className="text-sm font-semibold text-slate-100">
              Why Feature Selection & Top-10 Were Selected
            </h3>
            <ul className="text-xs text-slate-300 space-y-2 list-disc list-inside leading-relaxed">
              <li>
                <span className="font-semibold text-slate-100">84.6% Dimensionality Reduction:</span>{' '}
                Compressing from 65 features down to 10 eliminates redundant flow counters and cuts inference overhead for edge deployment.
              </li>
              <li>
                <span className="font-semibold text-slate-100">Higher Test Accuracy & F1:</span>{' '}
                Top-10 achieved <span className="font-mono text-cyan-300">97.70%</span> accuracy and <span className="font-mono text-cyan-300">98.60%</span> F1 on the untouched test set, outperforming the 65-feature Baseline (97.28% accuracy, 98.34% F1).
              </li>
              <li>
                <span className="font-semibold text-slate-100">Sub-3µs Inference Throughput:</span>{' '}
                Evaluates 306,201 test flows in <span className="font-mono text-cyan-300">0.633s</span> (~483,536 flows/sec).
              </li>
            </ul>
          </div>

          <div className="soc-card rounded-xl p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-100">
              Final Untouched Test Evaluation Metrics
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
              <div className="soc-card-subtle rounded-lg p-3">
                <div className="text-slate-400">Accuracy</div>
                <div className="text-base font-semibold text-cyan-300 mt-0.5">
                  {(evalM.accuracy * 100).toFixed(4)}%
                </div>
              </div>
              <div className="soc-card-subtle rounded-lg p-3">
                <div className="text-slate-400">Precision</div>
                <div className="text-base font-semibold text-emerald-300 mt-0.5">
                  {(evalM.precision * 100).toFixed(4)}%
                </div>
              </div>
              <div className="soc-card-subtle rounded-lg p-3">
                <div className="text-slate-400">Recall</div>
                <div className="text-base font-semibold text-blue-300 mt-0.5">
                  {(evalM.recall * 100).toFixed(4)}%
                </div>
              </div>
              <div className="soc-card-subtle rounded-lg p-3">
                <div className="text-slate-400">F1-Score</div>
                <div className="text-base font-semibold text-indigo-300 mt-0.5">
                  {(evalM.f1_score * 100).toFixed(4)}%
                </div>
              </div>
              <div className="soc-card-subtle rounded-lg p-3">
                <div className="text-slate-400">ROC-AUC</div>
                <div className="text-base font-semibold text-cyan-300 mt-0.5">
                  {(evalM.roc_auc * 100).toFixed(4)}%
                </div>
              </div>
              <div className="soc-card-subtle rounded-lg p-3">
                <div className="text-slate-400">Throughput</div>
                <div className="text-base font-semibold text-slate-200 mt-0.5">
                  {Math.round(evalM.test_samples_per_second).toLocaleString()}/s
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  )
}
