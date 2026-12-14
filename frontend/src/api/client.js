import axios from 'axios'

const rawBase = import.meta.env.VITE_API_BASE_URL
const baseURL = rawBase
  ? rawBase.replace(/\/+$/, '').endsWith('/api')
    ? rawBase.replace(/\/+$/, '')
    : `${rawBase.replace(/\/+$/, '')}/api`
  : '/api'

const api = axios.create({
  baseURL,
  timeout: 60000,
})

export const cepApi = {
  getHealth: () => api.get('/health').then((r) => r.data),
  getModelInfo: () => api.get('/model/info').then((r) => r.data),
  getModelMetrics: () => api.get('/model/metrics').then((r) => r.data),
  getFeatureImportance: () => api.get('/model/feature-importance').then((r) => r.data),
  getDatasetSummary: () => api.get('/dataset/summary').then((r) => r.data),
  getDatasetDistribution: () => api.get('/dataset/distribution').then((r) => r.data),
  getSampleCsvUrl: (rows = 40) => `${api.defaults.baseURL}/dataset/sample-csv?rows=${rows}`,

  predictSingle: (features) => api.post('/predict/single', { features }).then((r) => r.data),
  predictCsv: (file) => {
    const form = new FormData()
    form.append('file', file)
    return api.post('/predict/csv', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
    }).then((r) => r.data)
  },
  exportCsvPredictions: async (file) => {
    const form = new FormData()
    form.append('file', file)
    const resp = await api.post('/predict/csv/export', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      responseType: 'blob',
    })
    return resp.data
  },

  uploadPcap: (file) => {
    const form = new FormData()
    form.append('file', file)
    return api.post('/pcap/upload', form, {
      headers: { 'Content-Type': 'multipart/form-data' },
    }).then((r) => r.data)
  },
  getPcapStatus: (jobId) => api.get(`/pcap/status/${jobId}`).then((r) => r.data),
  getPcapExportUrl: (jobId) => `${api.defaults.baseURL}/pcap/export/${jobId}`,

  getGlobalShap: (sampleSize = 200) =>
    api.get(`/explain/global?sample_size=${sampleSize}`).then((r) => r.data),
  explainLocal: (features) =>
    api.post('/explain/local', { features }).then((r) => r.data),

  startReplay: (config) => api.post('/replay/start', config).then((r) => r.data),
  pauseReplay: () => api.post('/replay/pause').then((r) => r.data),
  resumeReplay: () => api.post('/replay/resume').then((r) => r.data),
  stopReplay: () => api.post('/replay/stop').then((r) => r.data),
  getReplayStatus: () => api.get('/replay/status').then((r) => r.data),
}

export function extractErrorMessage(err) {
  if (err?.response?.data?.detail) {
    return typeof err.response.data.detail === 'string'
      ? err.response.data.detail
      : JSON.stringify(err.response.data.detail)
  }
  return err?.message || 'An unexpected error occurred.'
}
