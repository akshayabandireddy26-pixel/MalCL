import { useEffect, useState } from 'react'
import {
  RefreshCw, Dna, Cpu, Layers3, Database,
  Download, Zap, Activity, AlertCircle, CheckCircle2
} from 'lucide-react'

const API = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export default function GenerativeReplay() {
  const [metadata, setMetadata] = useState(null)
  const [classId, setClassId] = useState('0')
  const [count, setCount] = useState(5)
  const [seed, setSeed] = useState(42)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [health, setHealth] = useState('connecting')

  useEffect(() => {
    fetch(`${API}/api/gan/metadata`)
      .then(response => {
        if (!response.ok) throw new Error('GAN metadata unavailable')
        return response.json()
      })
      .then(data => {
        setMetadata(data)
        setHealth('online')
      })
      .catch(() => {
        setHealth('offline')
        setError('Cannot connect to the GAN backend.')
      })
  }, [])

  async function generate() {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(`${API}/api/gan/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          class_id: Number(classId),
          count: Number(count),
          seed: Number(seed)
        })
      })

      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Generation failed')
      }

      setResult(data)

      // Classify GAN samples and save each prediction to history.
      const historyResponse = await fetch(`${API}/api/gan/classify`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          class_id: Number(classId),
          count: Number(count),
          seed: Number(seed)
        })
      })

      const historyData = await historyResponse.json()

      if (!historyResponse.ok) {
        throw new Error(
          historyData.detail || 'Samples generated, but history saving failed.'
        )
      }

      if (historyData.status !== 'success') {
        throw new Error('Samples generated, but history saving was unsuccessful.')
      }

      setResult({
        ...data,
        history_saved: true,
        classified_samples: historyData.classified_samples
      })
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  async function downloadCSV() {
    if (!result) return

    setError('')

    try {
      const response = await fetch(`${API}/api/gan/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          class_id: Number(classId),
          count: Number(count),
          seed: Number(seed)
        })
      })

      if (!response.ok) {
        const message = await response.text()
        throw new Error(message || 'CSV export failed')
      }

      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const link = document.createElement('a')

      link.href = url
      link.download = `malcl_${result.family}_${result.generated_samples}_samples.csv`
      document.body.appendChild(link)
      link.click()
      link.remove()
      window.URL.revokeObjectURL(url)
    } catch (err) {
      setError(err.message)
    }
  }

  return (
    <div className="page-content replay-page">
      <div className="module-page-heading">
        <div className="module-page-icon"><RefreshCw size={25}/></div>
        <div>
          <div className="eyebrow">GENERATIVE RESEARCH / SYNTHETIC DATA</div>
          <h1>Generative Replay</h1>
          <p>Conditional GAN generation laboratory for malware-family feature vectors.</p>
        </div>
      </div>

      <div className="replay-status-row">
        <span className={`replay-live ${health}`}>
          <span className="online-dot"/>
          GAN BACKEND {health.toUpperCase()}
        </span>
        <span className="chart-chip">LOCAL RESEARCH ENVIRONMENT</span>
      </div>

      <div className="stats-grid replay-stats">
        <div className="stat-card">
          <div className="stat-top">GAN ARCHITECTURE <Dna size={17}/></div>
          <div className="stat-value">WGAN-GP</div>
          <div className="stat-sub">With feature matching</div>
        </div>
        <div className="stat-card">
          <div className="stat-top">FAMILY CLASSES <Layers3 size={17}/></div>
          <div className="stat-value">{metadata?.family_classes ?? '—'}</div>
          <div className="stat-sub">Conditional label space</div>
        </div>
        <div className="stat-card">
          <div className="stat-top">FEATURE DIMENSIONS <Database size={17}/></div>
          <div className="stat-value">{metadata?.feature_dimensions?.toLocaleString() ?? '—'}</div>
          <div className="stat-sub">Per synthetic sample</div>
        </div>
        <div className="stat-card">
          <div className="stat-top">COMPUTE DEVICE <Cpu size={17}/></div>
          <div className="stat-value">{metadata?.device?.toUpperCase() ?? '—'}</div>
          <div className="stat-sub">Model inference device</div>
        </div>
      </div>

      <div className="dashboard-grid replay-grid">
        <section className="surface replay-control">
          <div className="panel-heading">
            <div>
              <h3>Conditional Sample Generator</h3>
              <p>Configure the GAN generation parameters.</p>
            </div>
            <span className="chart-chip">GAN V2</span>
          </div>

          <label className="replay-label">MALWARE FAMILY</label>
          <select
            className="replay-input"
            value={classId}
            onChange={e => setClassId(e.target.value)}
            disabled={!metadata || loading}
          >
            {metadata?.families?.map(family => (
              <option key={family.class_id} value={family.class_id}>
                {family.family} — Class {family.class_id}
              </option>
            ))}
          </select>

          <div className="replay-form-grid">
            <div>
              <label className="replay-label">SAMPLE COUNT</label>
              <input
                className="replay-input"
                type="number"
                min="1"
                max="500"
                value={count}
                onChange={e => setCount(e.target.value)}
                disabled={loading}
              />
            </div>
            <div>
              <label className="replay-label">RANDOM SEED</label>
              <input
                className="replay-input"
                type="number"
                min="0"
                value={seed}
                onChange={e => setSeed(e.target.value)}
                disabled={loading}
              />
            </div>
          </div>

          <button
            className="primary-button replay-generate"
            onClick={generate}
            disabled={loading || !metadata || count < 1 || count > 500}
          >
            <Zap size={16}/>
            {loading ? 'GENERATING...' : 'GENERATE SYNTHETIC SAMPLES'}
          </button>

          <div className="module-status">
            <Activity size={14}/> Generator runs locally using the trained GAN v2 checkpoint.
          </div>
        </section>

        <section className="surface replay-model">
          <div className="panel-heading">
            <div>
              <h3>Model Intelligence</h3>
              <p>Loaded generator configuration.</p>
            </div>
            <span className="status-pill">CHECKPOINT LOADED</span>
          </div>

          <div className="replay-model-visual">
            <div className="replay-model-core"><Dna size={34}/></div>
            <div className="replay-model-ring ring-a"/>
            <div className="replay-model-ring ring-b"/>
            <span className="replay-node node-a"/>
            <span className="replay-node node-b"/>
          </div>

          <div className="replay-detail">
            <span>Model version</span><strong>{metadata?.version ?? '—'}</strong>
          </div>
          <div className="replay-detail">
            <span>Checkpoint epoch</span><strong>{metadata?.checkpoint_epoch ?? '—'}</strong>
          </div>
          <div className="replay-detail">
            <span>Latent dimensions</span><strong>{metadata?.latent_dimensions ?? '—'}</strong>
          </div>
          <div className="replay-detail">
            <span>Family classes</span><strong>{metadata?.family_classes ?? '—'}</strong>
          </div>
        </section>
      </div>

      {error && (
        <div className="inline-message replay-error">
          <AlertCircle size={15}/> {error}
        </div>
      )}

      {result && (
        <section className="surface replay-results">
          <div className="panel-heading">
            <div>
              <h3><CheckCircle2 size={16}/> Generation Results</h3>
              <p>Synthetic feature generation completed successfully.</p>
            </div>
            <span className="status-pill">GENERATION SUCCESS</span>
          </div>

          <div className="dataset-facts">
            <div className="fact-card">
              <span>Generated samples</span>
              <strong>{result.generated_samples}</strong>
            </div>
            <div className="fact-card">
              <span>Malware family</span>
              <strong>{result.family}</strong>
            </div>
            <div className="fact-card">
              <span>Feature dimensions</span>
              <strong>{result.feature_dimensions.toLocaleString()}</strong>
            </div>
          </div>

          <h3 className="replay-subheading">Feature Distribution Statistics</h3>
          <div className="replay-stats-table">
            <div className="replay-table-head">
              <span>METRIC</span><span>SCALED</span><span>ORIGINAL</span>
            </div>
            {['minimum', 'maximum', 'mean', 'standard_deviation'].map(key => (
              <div className="replay-table-row" key={key}>
                <span>{key.replaceAll('_', ' ').toUpperCase()}</span>
                <strong>{result.scaled_statistics[key].toExponential(4)}</strong>
                <strong>{result.original_statistics[key].toExponential(4)}</strong>
              </div>
            ))}
          </div>

          <div className="inline-message">
            <AlertCircle size={15}/>
            Generation is verified. Synthetic-data realism and suitability for replay training have not yet been evaluated.
          </div>

          <button className="secondary-button replay-download" onClick={downloadCSV}>
            <Download size={15}/> EXPORT FULL CSV
          </button>
        </section>
      )}
    </div>
  )
}
