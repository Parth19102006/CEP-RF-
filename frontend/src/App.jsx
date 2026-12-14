import React, { useEffect, useState } from 'react'
import { cepApi } from './api/client'
import { Layout } from './components/Layout'
import { OverviewPage } from './pages/OverviewPage'
import { TrafficAnalysisPage } from './pages/TrafficAnalysisPage'
import { PcapAnalyzerPage } from './pages/PcapAnalyzerPage'
import { ShapExplainabilityPage } from './pages/ShapExplainabilityPage'
import { DatasetModelPage } from './pages/DatasetModelPage'
import { TrafficReplayPage } from './pages/TrafficReplayPage'

export function App() {
  const [activePage, setActivePage] = useState('overview')
  const [health, setHealth] = useState(null)
  const [selectedFlow, setSelectedFlow] = useState(null)
  const [selectedFlowLabel, setSelectedFlowLabel] = useState(null)

  useEffect(() => {
    const checkHealth = () => {
      cepApi.getHealth().then(setHealth).catch(() => setHealth(null))
    }
    checkHealth()
    const timer = setInterval(checkHealth, 15000)
    return () => clearInterval(timer)
  }, [])

  const handleExplainFlow = (features, label) => {
    setSelectedFlow(features)
    setSelectedFlowLabel(label)
    setActivePage('shap')
  }

  return (
    <Layout activePage={activePage} onNavigate={setActivePage} health={health}>
      {activePage === 'overview' && <OverviewPage onNavigate={setActivePage} />}
      {activePage === 'traffic' && <TrafficAnalysisPage onExplainFlow={handleExplainFlow} />}
      {activePage === 'pcap' && <PcapAnalyzerPage onExplainFlow={handleExplainFlow} />}
      {activePage === 'shap' && (
        <ShapExplainabilityPage
          selectedFlow={selectedFlow}
          selectedFlowLabel={selectedFlowLabel}
        />
      )}
      {activePage === 'dataset' && <DatasetModelPage />}
      {activePage === 'replay' && <TrafficReplayPage onExplainFlow={handleExplainFlow} />}
    </Layout>
  )
}

export default App
