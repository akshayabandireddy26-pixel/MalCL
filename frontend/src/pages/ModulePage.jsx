import { useEffect, useState } from 'react'
import {
  Upload, Database, BrainCircuit, Dna, RefreshCw, Activity,
  ChartNoAxesCombined, Network, ScanSearch, History
} from 'lucide-react'

const API = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

const configs = {
  '/scanner': { title: 'Malware Scanner', eyebrow: 'FILE ANALYSIS', description: 'Upload a supported sample to begin the malware analysis workflow.', icon: ScanSearch, status: 'Feature extraction integration pending.' },
  '/binary': { title: 'Binary Analysis', eyebrow: 'CNN CLASSIFICATION', description: 'Run the trained binary CNN against a real held-out dataset sample.', icon: BrainCircuit, status: 'Connected to the binary prediction API.' },
  '/families': { title: 'Family Intelligence', eyebrow: '57-CLASS CLASSIFIER', description: 'Identify malware families using the trained 57-class CNN.', icon: Network, status: 'Connected to the family prediction API.' },
  '/datasets': { title: 'Dataset Management', eyebrow: 'DATA LABORATORY', description: 'Inspect processed datasets and feature dimensions.', icon: Database, status: 'Processed datasets available locally.' },
  '/gan': { title: 'GAN Training', eyebrow: 'GENERATIVE MODEL LAB', description: 'Inspect GAN checkpoints and prepare training experiments.', icon: Dna, status: 'Training controls pending integration.' },
  '/replay': { title: 'Generative Replay', eyebrow: 'CONTINUAL LEARNING', description: 'Explore generated replay samples and experiment configuration.', icon: RefreshCw, status: 'Replay pipeline integration pending.' },
  '/continual': { title: 'Continual Learning', eyebrow: 'MODEL ADAPTATION', description: 'Manage sequential learning experiments and catastrophic forgetting evaluation.', icon: Activity, status: 'Experiment pipeline integration pending.' },
  '/performance': { title: 'Model Performance', eyebrow: 'EVALUATION ANALYTICS', description: 'Review model metrics and evaluation results.', icon: ChartNoAxesCombined, status: 'Metrics integration pending.' },
  '/history': { title: 'Prediction History', eyebrow: 'INFERENCE RECORDS', description: 'Review saved classification runs and analysis records.', icon: History, status: 'History storage integration pending.' }
}

export default function ModulePage() {
  const path = window.location.pathname
  const config = configs[path] || configs['/scanner']
  const Icon = config.icon

  const model = path === '/binary' ? 'binary' : 'family'
  const isPredictionPage = path === '/binary' || path === '/families'
  const sampleLimit = model === 'binary' ? 2000 : 8443

  const [sampleIndex, setSampleIndex] = useState('0')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [apiOnline, setApiOnline] = useState(false)

  useEffect(() => {
    let active = true

    fetch(`${API}/api/health`)
      .then(response => {
        if (!response.ok) throw new Error('API unavailable')
        return response.json()
      })
      .then(() => {
        if (active) setApiOnline(true)
      })
      .catch(() => {
        if (active) setApiOnline(false)
      })

    return () => { active = false }
  }, [])

  async function runPrediction() {
    const index = Number(sampleIndex)

    if (!Number.isInteger(index) || index < 0 || index >= sampleLimit) {
      setError(`Enter a sample index from 0 to ${sampleLimit - 1}.`)
      setResult(null)
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(
        `${API}/api/predict/sample/${index}?model=${model}`,
        { method: 'POST' }
      )

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction request failed.')
      }

      setResult(data)
      setApiOnline(true)
    } catch (err) {
      setError(err.message || 'Could not connect to the MalCL API.')
      setApiOnline(false)
    } finally {
      setLoading(false)
    }
  }

  const prediction = result?.prediction
  const confidence = prediction
    ? (prediction.confidence * 100).toFixed(2)
    : null
  const matched = result
    ? prediction.class_id === result.true_label
    : false

  return (
    <div className="page-content">
      <div className="module-page-heading">
        <div className="module-page-icon"><Icon size={25} /></div>
        <div>
          <div className="eyebrow">{config.eyebrow}</div>
          <h1>{config.title}</h1>
          <p>{config.description}</p>
        </div>
      </div>

      <div className="module-workspace surface">
        <div className="panel-heading">
          <div>
            <h3>Workspace</h3>
            <p>Model controls and research configuration</p>
          </div>
          <span className="chart-chip">LOCAL ENVIRONMENT</span>
        </div>

        {isPredictionPage && (
          <>
            <div className="upload-zone">
              <BrainCircuit size={34} />
              <h3>{model === 'binary' ? 'Binary CNN inference' : 'Malware family classification'}</h3>
              <p>
                Select a held-out test sample and run it through the trained{' '}
                {model === 'binary' ? 'binary CNN' : '57-class family CNN'}.
              </p>

              <div style={{ display: 'flex', gap: 12, justifyContent: 'center', alignItems: 'center', flexWrap: 'wrap', marginTop: 18 }}>
                <label htmlFor="sample-index">Test sample index</label>
                <input
                  id="sample-index"
                  type="number"
                  min="0"
                  max={sampleLimit - 1}
                  value={sampleIndex}
                  onChange={event => setSampleIndex(event.target.value)}
                  style={{ width: 110, padding: '10px 12px', borderRadius: 8 }}
                />
                <button
                  className="secondary-button"
                  onClick={runPrediction}
                  disabled={loading}
                >
                  {loading ? 'Running model...' : 'Run prediction'}
                </button>
              </div>

              <p style={{ marginTop: 12 }}>
                Available samples: {sampleLimit.toLocaleString()} · 2,381 features per sample
              </p>
            </div>

            {error && (
              <div className="inline-message" role="alert" style={{ marginTop: 16 }}>
                {error}
              </div>
            )}

            {result && prediction && (
              <div style={{ marginTop: 24 }}>
                <div className="panel-heading">
                  <div>
                    <h3>Prediction result</h3>
                    <p>Dataset sample #{result.sample_index} · {model.toUpperCase()} CNN</p>
                  </div>
                  <span className="chart-chip">{matched ? 'LABEL MATCH' : 'LABEL MISMATCH'}</span>
                </div>

                <div className="dataset-facts">
                  <Fact
                    label={model === 'family' ? 'Predicted family' : 'Predicted class ID'}
                    value={model === 'family' ? prediction.family : prediction.class_id}
                  />
                  <Fact label="Predicted class ID" value={prediction.class_id} />
                  <Fact label="Actual dataset label" value={result.true_label} />
                  <Fact label="Model confidence" value={`${confidence}%`} />
                  <Fact label="Prediction check" value={matched ? 'Match' : 'Mismatch'} />
                  <Fact label="Sample index" value={result.sample_index} />
                </div>

                {prediction.class_probabilities && (
                  <div style={{ marginTop: 18 }}>
                    <h4>Class probabilities</h4>
                    {prediction.class_probabilities.map((probability, index) => (
                      <div key={index} style={{ margin: '12px 0' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5 }}>
                          <span>Class {index}</span>
                          <strong>{(probability * 100).toFixed(2)}%</strong>
                        </div>
                        <div style={{ height: 7, background: 'rgba(120,150,170,.18)', borderRadius: 8, overflow: 'hidden' }}>
                          <div style={{ height: '100%', width: `${probability * 100}%`, background: '#35d5e8', borderRadius: 8 }} />
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                <p style={{ marginTop: 16, opacity: 0.7, fontSize: 12 }}>
                  A single sample match is not a measure of overall model accuracy.
                  Binary class meanings have not yet been verified.
                </p>
              </div>
            )}
          </>
        )}

        {path === '/scanner' && (
          <div className="upload-zone">
            <Upload size={34} />
            <h3>Upload a malware sample</h3>
            <p>Executable feature extraction is not connected yet. File uploads will be enabled after that pipeline is validated.</p>
          </div>
        )}

        {path === '/datasets' && (
          <div className="dataset-facts">
            <Fact label="Family training samples" value="56,849" />
            <Fact label="Family test samples" value="8,443" />
            <Fact label="Binary training samples" value="10,000" />
            <Fact label="Binary test samples" value="2,000" />
            <Fact label="Feature dimensions" value="2,381" />
            <Fact label="Family labels" value="57" />
          </div>
        )}

        {path === '/gan' && (
          <div className="dataset-facts">
            <Fact label="GAN checkpoint groups" value="2" />
            <Fact label="GAN variants" value="Original / V2" />
            <Fact label="Training history" value="Available" />
          </div>
        )}

        {path === '/performance' && (
          <div className="dataset-facts">
            <Fact label="Family confusion matrix" value="Available" />
            <Fact label="Binary confusion matrix" value="Available" />
            <Fact label="Family predictions" value="Available" />
            <Fact label="Binary metrics" value="Available" />
          </div>
        )}

        {!['/scanner', '/binary', '/families', '/datasets', '/gan', '/performance'].includes(path) && (
          <div className="upload-zone">
            <RefreshCw size={34} />
            <h3>Research module</h3>
            <p>This workspace is being prepared for integration with the existing research pipeline.</p>
          </div>
        )}

        <div className="module-status">
          <span className="online-dot" />
          API: {apiOnline ? 'Connected' : 'Not connected'} · {config.status}
        </div>
      </div>
    </div>
  )
}

function Fact({ label, value }) {
  return (
    <div className="fact-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  )
}
