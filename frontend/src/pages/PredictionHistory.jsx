import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Activity, Search, RefreshCw, Clock3, BrainCircuit,
  CheckCircle2, XCircle, MessageSquare, History
} from 'lucide-react'

const API = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '')

export default function PredictionHistory() {
  const [records, setRecords] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [model, setModel] = useState('all')
  const [feedbackBusy, setFeedbackBusy] = useState(null)

  const loadHistory = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const response = await fetch(`${API}/api/history?limit=200&offset=0`)
      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Unable to load prediction history.')
      }

      setRecords(data.items || [])
    } catch (err) {
      setError(err.message || 'Could not connect to the MalCL API.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadHistory()
  }, [loadHistory])

  const filtered = useMemo(() => {
    const term = search.trim().toLowerCase()

    return records.filter(record => {
      const matchesModel = model === 'all' || record.model_type === model

      const searchable = [
        record.id,
        record.predicted_label,
        record.predicted_class_id,
        record.model_type,
        record.source,
        record.sample_index,
        record.model_version
      ].join(' ').toLowerCase()

      return matchesModel && (!term || searchable.includes(term))
    })
  }, [records, model, search])

  const correct = records.filter(record => record.is_correct === 1).length
  const reviewed = records.filter(record => record.feedback_label).length
  const averageConfidence = records.length
    ? records.reduce((sum, record) => sum + (record.confidence || 0), 0) / records.length
    : 0

  async function submitFeedback(id, label) {
    setFeedbackBusy(id)
    setError('')

    try {
      const response = await fetch(`${API}/api/history/${id}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ feedback_label: label })
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Feedback submission failed.')
      }

      await loadHistory()
    } catch (err) {
      setError(err.message || 'Could not save feedback.')
    } finally {
      setFeedbackBusy(null)
    }
  }

  const cardStyle = {
    background: 'linear-gradient(145deg,#111d2e,#0e1726)',
    border: '1px solid #223149',
    borderRadius: 12,
    padding: 18
  }

  const muted = { color: '#8292aa', fontSize: 11 }

  return (
    <div className="page-content">
      <div className="module-page-heading">
        <div className="module-page-icon"><History size={25}/></div>
        <div>
          <div className="eyebrow">INFERENCE RECORDS</div>
          <h1>Prediction History</h1>
          <p>Review saved malware classification predictions and researcher feedback.</p>
        </div>
      </div>

      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit,minmax(170px,1fr))',
        gap: 14,
        marginBottom: 20
      }}>
        <div style={cardStyle}>
          <div style={muted}>TOTAL PREDICTIONS</div>
          <div style={{fontSize: 27, fontWeight: 700, marginTop: 9}}>
            {records.length}
          </div>
          <small style={muted}>Saved inference records</small>
        </div>

        <div style={cardStyle}>
          <div style={muted}>DATASET LABEL MATCHES</div>
          <div style={{fontSize: 27, fontWeight: 700, marginTop: 9}}>
            {correct}
          </div>
          <small style={muted}>Predictions matching known labels</small>
        </div>

        <div style={cardStyle}>
          <div style={muted}>AVERAGE CONFIDENCE</div>
          <div style={{fontSize: 27, fontWeight: 700, marginTop: 9}}>
            {(averageConfidence * 100).toFixed(2)}%
          </div>
          <small style={muted}>Across loaded records</small>
        </div>

        <div style={cardStyle}>
          <div style={muted}>FEEDBACK RECEIVED</div>
          <div style={{fontSize: 27, fontWeight: 700, marginTop: 9}}>
            {reviewed}
          </div>
          <small style={muted}>Researcher-reviewed records</small>
        </div>
      </div>

      <div className="surface">
        <div className="panel-heading" style={{marginBottom: 20}}>
          <div>
            <h3><Activity size={15} style={{verticalAlign: 'middle', marginRight: 7}}/>
              INFERENCE DATABASE
            </h3>
            <p>Live records retrieved from the MalCL SQLite database</p>
          </div>
          <button
            className="secondary-button"
            onClick={loadHistory}
            disabled={loading}
          >
            <RefreshCw size={13} style={{verticalAlign: 'middle', marginRight: 6}}/>
            Refresh
          </button>
        </div>

        <div style={{
          display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 18
        }}>
          <div style={{
            flex: '1 1 220px', display: 'flex', alignItems: 'center',
            gap: 9, border: '1px solid #34445c', borderRadius: 8,
            padding: '0 12px', background: '#0e1929'
          }}>
            <Search size={15} color="#8292aa"/>
            <input
              aria-label="Search prediction records"
              value={search}
              onChange={event => setSearch(event.target.value)}
              placeholder="Search family, ID, model or sample..."
              style={{
                flex: 1, minWidth: 0, background: 'transparent',
                border: 0, outline: 0, color: '#e5edf9',
                padding: '11px 0', fontSize: 11
              }}
            />
          </div>

          <select
            value={model}
            onChange={event => setModel(event.target.value)}
            aria-label="Filter by model"
            style={{
              background: '#111d2e', color: '#dce8f5',
              border: '1px solid #34445c', borderRadius: 8,
              padding: '10px 13px', fontSize: 11
            }}
          >
            <option value="all">All models</option>
            <option value="family">Family CNN</option>
            <option value="binary">Binary CNN</option>
          </select>
        </div>

        {error && (
          <div className="inline-message" role="alert">{error}</div>
        )}

        {loading ? (
          <div className="upload-zone">
            <RefreshCw size={25}/>
            <p>Loading prediction records...</p>
          </div>
        ) : filtered.length === 0 ? (
          <div className="upload-zone">
            <History size={30}/>
            <h3>No matching predictions</h3>
            <p>Run a prediction or change your search and filter.</p>
          </div>
        ) : (
          <div style={{overflowX: 'auto'}}>
            <table style={{
              width: '100%', borderCollapse: 'collapse',
              minWidth: 850, fontSize: 11, textAlign: 'left'
            }}>
              <thead>
                <tr style={{color: '#8292aa', borderBottom: '1px solid #293b54'}}>
                  {['ID / TIME', 'MODEL', 'PREDICTION', 'CONFIDENCE',
                    'LABEL CHECK', 'FEEDBACK'].map(label => (
                    <th key={label} style={{padding: '13px 10px', fontWeight: 600}}>
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filtered.map(record => (
                  <tr key={record.id} style={{borderBottom: '1px solid #223149'}}>
                    <td style={{padding: '14px 10px'}}>
                      <strong>#{record.id}</strong>
                      <div style={{...muted, marginTop: 5}}>
                        <Clock3 size={11} style={{verticalAlign: 'middle', marginRight: 4}}/>
                        {new Date(record.created_at).toLocaleString()}
                      </div>
                      {record.sample_index !== null && (
                        <div style={muted}>Sample #{record.sample_index}</div>
                      )}
                    </td>

                    <td style={{padding: '14px 10px'}}>
                      <BrainCircuit size={13} style={{verticalAlign: 'middle', marginRight: 5}}/>
                      {record.model_type === 'family' ? 'Family CNN' : 'Binary CNN'}
                      <div style={muted}>{record.model_version || 'Version not specified'}</div>
                    </td>

                    <td style={{padding: '14px 10px'}}>
                      <strong style={{color: '#65ded9'}}>
                        {record.predicted_label}
                      </strong>
                      <div style={muted}>Class ID: {record.predicted_class_id}</div>
                    </td>

                    <td style={{padding: '14px 10px'}}>
                      <strong>{(Number(record.confidence || 0) * 100).toFixed(2)}%</strong>
                    </td>

                    <td style={{padding: '14px 10px'}}>
                      {record.is_correct === 1 ? (
                        <span style={{color: '#59dfb0'}}>
                          <CheckCircle2 size={13} style={{verticalAlign: 'middle', marginRight: 4}}/>
                          Match
                        </span>
                      ) : record.is_correct === 0 ? (
                        <span style={{color: '#ff8293'}}>
                          <XCircle size={13} style={{verticalAlign: 'middle', marginRight: 4}}/>
                          Mismatch
                        </span>
                      ) : <span style={muted}>Not evaluated</span>}
                    </td>

                    <td style={{padding: '14px 10px'}}>
                      {record.feedback_label ? (
                        <span style={{color: '#59dfb0'}}>{record.feedback_label}</span>
                      ) : (
                        <div style={{display: 'flex', gap: 5}}>
                          <button
                            className="secondary-button"
                            disabled={feedbackBusy === record.id}
                            onClick={() => submitFeedback(record.id, 'correct')}
                            title="Confirm prediction"
                          >
                            <CheckCircle2 size={13}/>
                          </button>
                          <button
                            className="secondary-button"
                            disabled={feedbackBusy === record.id}
                            onClick={() => submitFeedback(record.id, 'incorrect')}
                            title="Flag prediction for review"
                          >
                            <XCircle size={13}/>
                          </button>
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div style={{
          ...muted, marginTop: 17, display: 'flex',
          justifyContent: 'space-between', flexWrap: 'wrap', gap: 8
        }}>
          <span>Showing {filtered.length} of {records.length} loaded records</span>
          <span><MessageSquare size={11} style={{verticalAlign: 'middle', marginRight: 4}}/>
            Feedback is stored for researcher review, not automatic retraining.
          </span>
        </div>
      </div>
    </div>
  )
}
