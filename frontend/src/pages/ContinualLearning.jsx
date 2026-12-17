import { useMemo, useState } from 'react'
import {
  Activity, BrainCircuit, Database, Layers3, ShieldAlert,
  GitBranch, FlaskConical, Info, CheckCircle2, Clock3
} from 'lucide-react'

const augmentationResults = [
  { name: 'Real data only', accuracy: 0.6426625607, balanced: 0.6246738367, macroF1: 0.6023348559, weightedF1: 0.6086726848 },
  { name: 'Real + GAN V2', accuracy: 0.6466895653, balanced: 0.6293483501, macroF1: 0.6040866714, weightedF1: 0.6099961841 },
  { name: 'Real + GAN V3', accuracy: 0.6404121758, balanced: 0.6238798246, macroF1: 0.6024409644, weightedF1: 0.6088891634 },
]

const v31Results = [
  { epoch: 2, macroF1: 0.5447235126, presenceLoss: 0.5925166702, meanMae: 0.242680, stdMae: 0.360085 },
  { epoch: 7, macroF1: 0.549537, presenceLoss: 0.605351, meanMae: 0.219086, stdMae: 0.357189 },
  { epoch: 10, macroF1: 0.538738, presenceLoss: 0.650727, meanMae: 0.203698, stdMae: 0.336881 },
]

const pct = value => `${(value * 100).toFixed(2)}%`
const f4 = value => Number(value).toFixed(4)

function MetricCard({ label, value, note, icon: Icon }) {
  return (
    <div className="stat-card">
      <div className="stat-top">{label} <Icon size={17} /></div>
      <div className="stat-value">{value}</div>
      <div className="stat-sub">{note}</div>
    </div>
  )
}

function SectionTitle({ icon: Icon, title, subtitle, tag }) {
  return (
    <div className="panel-heading">
      <div>
        <h3><Icon size={17} style={{ verticalAlign: 'middle', marginRight: 7 }} />{title}</h3>
        <p>{subtitle}</p>
      </div>
      {tag && <span className="chart-chip">{tag}</span>}
    </div>
  )
}

export default function ContinualLearning() {
  const [replaySource, setReplaySource] = useState('GAN V2')
  const [replayRatio, setReplayRatio] = useState('50')
  const [replayCount, setReplayCount] = useState('100')
  const [stage, setStage] = useState('stage-1')

  const best = useMemo(
    () => [...augmentationResults].sort((a, b) => b.macroF1 - a.macroF1)[0],
    []
  )

  return (
    <div className="page-content">
      <div className="module-page-heading">
        <div className="module-page-icon"><BrainCircuit size={25} /></div>
        <div>
          <div className="eyebrow">MODEL ADAPTATION / RESEARCH EXPERIMENTS</div>
          <h1>Continual Learning</h1>
          <p>Explore replay-based learning evidence, model retention requirements and experiment planning.</p>
        </div>
      </div>

      <div className="replay-status-row">
        <span className="replay-live online"><span className="online-dot" /> RESEARCH DATA AVAILABLE</span>
        <span className="chart-chip">EXPERIMENT REVIEW · NO TRAINING RUNNING</span>
      </div>

      <div className="stats-grid replay-stats">
        <MetricCard label="FAMILY CLASSES" value="57" note="Existing malware label space" icon={Layers3} />
        <MetricCard label="FEATURE DIMENSIONS" value="2,381" note="Per sample vector" icon={Database} />
        <MetricCard label="BEST AUGMENTATION" value="GAN V2" note="Highest macro-F1 in recorded comparison" icon={Activity} />
        <MetricCard label="FORGETTING SCORE" value="N/A" note="Sequential task evaluation not yet run" icon={ShieldAlert} />
      </div>

      <div className="dashboard-grid replay-grid">
        <section className="surface replay-control">
          <SectionTitle icon={GitBranch} title="Incremental learning plan" subtitle="Configure a research plan; this page does not start training." tag="PLANNING ONLY" />
          <label className="replay-label" htmlFor="cl-stage">LEARNING STAGE</label>
          <select id="cl-stage" className="replay-input" value={stage} onChange={e => setStage(e.target.value)}>
            <option value="stage-1">Stage 1 — Initial model baseline</option>
            <option value="stage-2">Stage 2 — Add incoming family data</option>
            <option value="stage-3">Stage 3 — Evaluate retention</option>
          </select>

          <label className="replay-label" htmlFor="cl-replay-source" style={{ marginTop: 16 }}>REPLAY SOURCE</label>
          <select id="cl-replay-source" className="replay-input" value={replaySource} onChange={e => setReplaySource(e.target.value)}>
            <option>GAN V2</option>
            <option>Real-data replay</option>
            <option>GAN V3 (research only)</option>
            <option>GAN V3.1 (research only)</option>
          </select>

          <div className="replay-form-grid" style={{ marginTop: 16 }}>
            <div>
              <label className="replay-label" htmlFor="cl-ratio">REPLAY RATIO (%)</label>
              <input id="cl-ratio" className="replay-input" type="number" min="0" max="100" value={replayRatio} onChange={e => setReplayRatio(e.target.value)} />
            </div>
            <div>
              <label className="replay-label" htmlFor="cl-count">PLANNED SAMPLES / CLASS</label>
              <input id="cl-count" className="replay-input" type="number" min="1" max="10000" value={replayCount} onChange={e => setReplayCount(e.target.value)} />
            </div>
          </div>

          <div className="inline-message" style={{ marginTop: 18 }}>
            <Info size={15} />
            Plan preview only: {stage.replace('-', ' ').toUpperCase()} · {replaySource} · {replayRatio || 0}% replay · {replayCount || 0} planned samples per class. No model weights or datasets are modified.
          </div>
        </section>

        <section className="surface replay-model">
          <SectionTitle icon={FlaskConical} title="Experiment readiness" subtitle="What is available and what remains to be measured." tag="CURRENT STATUS" />
          <div className="replay-detail"><span>Family CNN checkpoint</span><strong>Available</strong></div>
          <div className="replay-detail"><span>GAN V2 checkpoint</span><strong>Active in replay module</strong></div>
          <div className="replay-detail"><span>GAN V3 / V3.1 results</span><strong>Evaluation only</strong></div>
          <div className="replay-detail"><span>Sequential task protocol</span><strong>Not implemented</strong></div>
          <div className="replay-detail"><span>Forgetting / backward transfer</span><strong>Not measured</strong></div>
          <div className="replay-detail"><span>Continual training endpoint</span><strong>Not available</strong></div>
          <div className="inline-message" style={{ marginTop: 16 }}>
            <Clock3 size={15} />
            This module presents verified offline experiments and planning controls. It does not claim to run incremental training.
          </div>
        </section>
      </div>

      <section className="surface replay-results" style={{ marginTop: 22 }}>
        <SectionTitle icon={Activity} title="Classifier augmentation comparison" subtitle="ExtraTrees evaluation on the original held-out real test set; 50% augmentation ratio." tag="RECORDED RESULT" />
        <div className="replay-stats-table">
          <div className="replay-table-head">
            <span>EXPERIMENT</span><span>ACCURACY</span><span>MACRO F1</span>
          </div>
          {augmentationResults.map(item => (
            <div className="replay-table-row" key={item.name}>
              <span>{item.name}</span>
              <strong>{pct(item.accuracy)}</strong>
              <strong>{pct(item.macroF1)}</strong>
            </div>
          ))}
        </div>
        <div className="dataset-facts" style={{ marginTop: 16 }}>
          <div className="fact-card"><span>Best recorded macro F1</span><strong>{pct(best.macroF1)}</strong></div>
          <div className="fact-card"><span>Balanced accuracy (GAN V2)</span><strong>{pct(augmentationResults[1].balanced)}</strong></div>
          <div className="fact-card"><span>Weighted F1 (GAN V2)</span><strong>{pct(augmentationResults[1].weightedF1)}</strong></div>
        </div>
        <div className="inline-message" style={{ marginTop: 16 }}>
          <Info size={15} />
          GAN V2 improves macro F1 by about 0.18 percentage points over real-only in this experiment. This is an augmentation comparison, not proof of reduced catastrophic forgetting.
        </div>
      </section>

      <section className="surface replay-results" style={{ marginTop: 22 }}>
        <SectionTitle icon={Layers3} title="GAN V3.1 validation checkpoints" subtitle="Recorded validation metrics across selected epochs." tag="VALIDATION ONLY" />
        <div className="replay-stats-table">
          <div className="replay-table-head">
            <span>EPOCH</span><span>MACRO FAMILY F1</span><span>PRESENCE LOSS</span>
          </div>
          {v31Results.map(item => (
            <div className="replay-table-row" key={item.epoch}>
              <span>Epoch {item.epoch}</span>
              <strong>{f4(item.macroF1)}</strong>
              <strong>{f4(item.presenceLoss)}</strong>
            </div>
          ))}
        </div>
        <div className="dataset-facts" style={{ marginTop: 16 }}>
          <div className="fact-card"><span>Epoch 7 feature mean MAE</span><strong>{f4(v31Results[1].meanMae)}</strong></div>
          <div className="fact-card"><span>Epoch 10 feature std MAE</span><strong>{f4(v31Results[2].stdMae)}</strong></div>
          <div className="fact-card"><span>Validation samples</span><strong>11,370</strong></div>
        </div>
        <p className="module-status" style={{ marginTop: 12 }}>
          Epoch 7 had the best macro family F1 among these checkpoints; epoch 10 had the lowest feature mean and standard-deviation MAE. These are GAN validation metrics, not continual-learning retention scores.
        </p>
      </section>

      <section className="surface replay-results" style={{ marginTop: 22 }}>
        <SectionTitle icon={ShieldAlert} title="Forgetting and retention evaluation" subtitle="Metrics required before claiming continual-learning performance." tag="NOT YET MEASURED" />
        <div className="dataset-facts">
          <div className="fact-card"><span>Average accuracy across tasks</span><strong>Not measured</strong></div>
          <div className="fact-card"><span>Forgetting measure</span><strong>Not measured</strong></div>
          <div className="fact-card"><span>Backward transfer</span><strong>Not measured</strong></div>
          <div className="fact-card"><span>Old-class retention</span><strong>Not measured</strong></div>
        </div>
        <div className="inline-message" style={{ marginTop: 16 }}>
          <CheckCircle2 size={15} />
          The interface is connected to existing research evidence. A sequential task split, per-stage evaluation matrix and repeatable training/evaluation pipeline are still required to calculate these metrics.
        </div>
      </section>
    </div>
  )
}
