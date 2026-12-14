import React, { useEffect, useState } from 'react'
import {
  Activity,
  Cpu,
  Target,
  ShieldAlert,
  Gauge,
  CheckCircle2,
  Info,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  PieChart,
  Pie,
  Cell,
  Legend,
} from 'recharts'
import { cepApi, extractErrorMessage } from '../api/client'
import { StatCard } from '../components/StatCard'
import { LoadingState, ErrorState } from '../components/StateViews'

const COLORS = {
  benign: '#10b981',
  malicious: '#f43f5e',
  cyan: '#22d3ee',
  blue: '#3b82f6',
  slate: '#64748b',
}

export function OverviewPage({ onNavigate }) {
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)
  const [metricsData, setMetricsData] = useState(null)
  const [importance, setImportance] = useState(null)

  const loadData = async () => {
    setLoading(true)
    setError(null)
    try {
      const [info, metrics, imp] = await Promise.all([
        cepApi.getModelInfo(),
        cepApi.getModelMetrics(),
        cepApi.getFeatureImportance(),
      ])
      setModelInfo(info)
      setMetricsData(metrics)
      setImportance(imp)
    } catch (err) {
      setError(extractErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadData()
  }, [])

  if (loading) return <LoadingState message="Loading model evaluation artifacts..." />
  if (error) return <ErrorState title="Failed to load overview" message={error} onRetry={loadData} />

  const evalMetrics = metricsData.evaluation_metrics
  const cm = evalMetrics.confusion_matrix

  const predictedBenignTotal = cm.tn + cm.fn
  const predictedMaliciousTotal = cm.tp + cm.fp
  const predDistData = [
    { name: 'Benign (Predicted)', value: predictedBenignTotal, color: COLORS.benign },
    { name: 'Malicious / DDoS (Predicted)', value: predictedMaliciousTotal, color: COLORS.malicious },
  ]

  const gtBenignTotal = metricsData.test_class_counts['0_Benign']
  const gtMaliciousTotal = metricsData.test_class_counts['1_Attack']
  const gtDistData = [
    { name: 'Benign (Ground Truth)', value: gtBenignTotal, color: '#34d399' },
    { name: 'Attack / DDoS (Ground Truth)', value: gtMaliciousTotal, color: '#fb7185' },
  ]

  const comparisonData = (metricsData.three_way_comparison || []).map((m) => ({
    name: m.feature_set,
    Accuracy: +(m.accuracy * 100).toFixed(2),
    Precision: +(m.precision * 100).toFixed(2),
    Recall: +(m.recall * 100).toFixed(2),
    'F1-Score': +(m.f1 * 100).toFixed(2),
    'ROC-AUC': +(m.roc_auc * 100).toFixed(2),
  }))

  const featureChartData = (importance?.features || []).map((f) => ({
    name: f.feature,
    importance: +(f.importance * 100).toFixed(2),
  }))

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-50">
            Security Operations Overview
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            {modelInfo.model_name} • Dataset: <span className="text-cyan-400 font-medium">{modelInfo.dataset}</span> • {modelInfo.feature_count} Selected Features
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => onNavigate('traffic')}
            className="px-3.5 py-2 rounded-lg text-xs font-medium bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 hover:bg-cyan-500/25 transition cursor-pointer"
          >
            Analyze CSV Traffic
          </button>
          <button
            onClick={() => onNavigate('shap')}
            className="px-3.5 py-2 rounded-lg text-xs font-medium bg-blue-500/15 text-blue-300 border border-blue-500/30 hover:bg-blue-500/25 transition cursor-pointer"
          >
            Explore SHAP Explainability
          </button>
        </div>
      </div>

      {/* Historical vs Live Notice */}
      <div className="rounded-xl px-4 py-3 bg-blue-950/35 border border-blue-500/25 flex items-start gap-3">
        <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
        <p className="text-xs text-slate-300 leading-relaxed">
          <span className="font-semibold text-blue-300">Historical Evaluation Benchmark:</span>{' '}
          Metrics below come from the untouched held-out CIC-DDoS2019 test evaluation ({evalMetrics.test_samples.toLocaleString()} flows) recorded in{' '}
          <code className="text-cyan-300">{metricsData.source_artifact}</code>. Upload new traffic in{' '}
          <span className="text-slate-100 font-medium">Traffic Analysis</span> or{' '}
          <span className="text-slate-100 font-medium">PCAP Analyzer</span> to run live inference.
        </p>
      </div>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <StatCard
          label="Accuracy"
          value={`${(evalMetrics.accuracy * 100).toFixed(2)}%`}
          subtext={`${evalMetrics.test_samples.toLocaleString()} test flows`}
          icon={CheckCircle2}
          accent="cyan"
        />
        <StatCard
          label="Precision"
          value={`${(evalMetrics.precision * 100).toFixed(2)}%`}
          subtext={`Only ${cm.fp} false positives`}
          icon={Target}
          accent="emerald"
        />
        <StatCard
          label="Recall"
          value={`${(evalMetrics.recall * 100).toFixed(2)}%`}
          subtext={`${cm.tp.toLocaleString()} attacks detected`}
          icon={ShieldAlert}
          accent="blue"
        />
        <StatCard
          label="F1-Score"
          value={`${(evalMetrics.f1_score * 100).toFixed(2)}%`}
          subtext="Harmonic mean (Attack)"
          icon={Activity}
          accent="cyan"
        />
        <StatCard
          label="ROC-AUC"
          value={`${(evalMetrics.roc_auc * 100).toFixed(2)}%`}
          subtext={`${Math.round(evalMetrics.test_samples_per_second).toLocaleString()} flows/sec`}
          icon={Gauge}
          accent="blue"
        />
      </div>

      {/* Model Summary Strip */}
      <div className="soc-card rounded-xl p-4 grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
        <div>
          <div className="text-slate-400">Primary Model</div>
          <div className="font-semibold text-slate-100 mt-0.5 flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            Optimized Random Forest
          </div>
        </div>
        <div>
          <div className="text-slate-400">Selected Features</div>
          <div className="font-semibold text-slate-100 mt-0.5 font-mono">
            {modelInfo.feature_count} (84.6% reduction)
          </div>
        </div>
        <div>
          <div className="text-slate-400">Inference Latency</div>
          <div className="font-semibold text-slate-100 mt-0.5 font-mono">
            {evalMetrics.test_prediction_time_per_sample_us.toFixed(2)} µs / flow
          </div>
        </div>
        <div>
          <div className="text-slate-400">Training Fit Time</div>
          <div className="font-semibold text-slate-100 mt-0.5 font-mono">
            {modelInfo.training_time_seconds.toFixed(2)} s (300 trees)
          </div>
        </div>
      </div>

      {/* Charts Row 1: Prediction vs Benign/Attack Distribution + Model Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="soc-card rounded-xl p-5">
          <h2 className="text-sm font-semibold text-slate-100">
            Test Set Prediction vs. Ground-Truth Distribution
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 mb-4">
            Held-out test partition ({evalMetrics.test_samples.toLocaleString()} flows)
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 h-64">
            <div className="flex flex-col items-center">
              <span className="text-[11px] font-medium text-slate-400 mb-1">
                Model Predictions
              </span>
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={predDistData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={45}
                    outerRadius={72}
                    paddingAngle={2}
                  >
                    {predDistData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#1e293b',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                    formatter={(val) => Number(val).toLocaleString()}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="flex flex-col items-center">
              <span className="text-[11px] font-medium text-slate-400 mb-1">
                Ground Truth Labels
              </span>
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={gtDistData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={45}
                    outerRadius={72}
                    paddingAngle={2}
                  >
                    {gtDistData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#1e293b',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                    formatter={(val) => Number(val).toLocaleString()}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        <div className="soc-card rounded-xl p-5">
          <h2 className="text-sm font-semibold text-slate-100">
            Model Performance Metric Comparison
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 mb-4">
            Post-HT evaluation across Baseline (65), Top-10 (10), and Random_12_07 (12)
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                <YAxis domain={[95, 100]} stroke="#94a3b8" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#1e293b',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="Accuracy" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Precision" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Recall" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="F1-Score" fill="#818cf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Charts Row 2: Top Feature Importance + Confusion Matrix Heatmap */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="soc-card rounded-xl p-5">
          <h2 className="text-sm font-semibold text-slate-100">
            Top-10 Feature Importance (Gini Impurity)
          </h2>
          <p className="text-xs text-slate-400 mt-0.5 mb-4">
            Relative contribution inside <code className="text-cyan-300">rf_final_top_10.joblib</code>
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={featureChartData} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} unit="%" />
                <YAxis
                  type="category"
                  dataKey="name"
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
                  formatter={(v) => [`${v}%`, 'Importance']}
                />
                <Bar dataKey="importance" fill="#06b6d4" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="soc-card rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Confusion Matrix Heatmap
            </h2>
            <p className="text-xs text-slate-400 mt-0.5 mb-5">
              Held-out test evaluation • Actual vs. Predicted classification
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center items-center my-auto">
            <div />
            <div className="text-xs font-semibold text-slate-400 pb-1">
              Predicted: Benign (0)
            </div>
            <div className="text-xs font-semibold text-slate-400 pb-1">
              Predicted: Attack (1)
            </div>

            <div className="text-xs font-semibold text-slate-400 text-right pr-3">
              Actual: Benign (0)
            </div>
            <div className="rounded-xl p-5 bg-emerald-500/20 border border-emerald-500/40">
              <div className="text-[11px] uppercase tracking-wider text-emerald-300 font-medium">
                True Negative
              </div>
              <div className="text-2xl font-bold font-mono text-emerald-100 mt-1">
                {cm.tn.toLocaleString()}
              </div>
              <div className="text-[11px] text-emerald-300/80 mt-1">
                {((cm.tn / (cm.tn + cm.fp)) * 100).toFixed(2)}% specificity
              </div>
            </div>
            <div className="rounded-xl p-5 bg-amber-500/15 border border-amber-500/35">
              <div className="text-[11px] uppercase tracking-wider text-amber-300 font-medium">
                False Positive
              </div>
              <div className="text-2xl font-bold font-mono text-amber-100 mt-1">
                {cm.fp.toLocaleString()}
              </div>
              <div className="text-[11px] text-amber-300/80 mt-1">
                {((cm.fp / (cm.tn + cm.fp)) * 100).toFixed(2)}% false alarm
              </div>
            </div>

            <div className="text-xs font-semibold text-slate-400 text-right pr-3">
              Actual: Attack (1)
            </div>
            <div className="rounded-xl p-5 bg-rose-500/15 border border-rose-500/35">
              <div className="text-[11px] uppercase tracking-wider text-rose-300 font-medium">
                False Negative
              </div>
              <div className="text-2xl font-bold font-mono text-rose-100 mt-1">
                {cm.fn.toLocaleString()}
              </div>
              <div className="text-[11px] text-rose-300/80 mt-1">
                {((cm.fn / (cm.fn + cm.tp)) * 100).toFixed(2)}% missed
              </div>
            </div>
            <div className="rounded-xl p-5 bg-cyan-500/20 border border-cyan-500/40">
              <div className="text-[11px] uppercase tracking-wider text-cyan-300 font-medium">
                True Positive
              </div>
              <div className="text-2xl font-bold font-mono text-cyan-100 mt-1">
                {cm.tp.toLocaleString()}
              </div>
              <div className="text-[11px] text-cyan-300/80 mt-1">
                {((cm.tp / (cm.fn + cm.tp)) * 100).toFixed(2)}% recall
              </div>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-800/80 text-[11px] text-slate-400 flex justify-between">
            <span>Total Test Samples: {evalMetrics.test_samples.toLocaleString()}</span>
            <span>Source: final_post_ht_top_10_results.json</span>
          </div>
        </div>
      </div>
    </div>
  )
}
