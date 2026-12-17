import {
  Activity, ArrowUpRight, BrainCircuit, Bug, ChevronRight,
  CircleDot, Cpu, Database, Fingerprint, Network, Radar,
  ScanLine, ShieldAlert, ShieldCheck, Terminal, Zap
} from 'lucide-react'
import { Link } from 'react-router-dom'

const incidents = [
  { id: 'EVT-001', name: 'Unknown executable signature', type: 'FILE ANALYSIS', level: 'HIGH', time: 'DEMO EVENT' },
  { id: 'EVT-002', name: 'Unusual feature pattern detected', type: 'BEHAVIOUR', level: 'MEDIUM', time: 'DEMO EVENT' },
  { id: 'EVT-003', name: 'Family classification request', type: 'MODEL INFERENCE', level: 'INFO', time: 'DEMO EVENT' },
  { id: 'EVT-004', name: 'Binary model evaluation', type: 'RESEARCH', level: 'INFO', time: 'DEMO EVENT' }
]

const modules = [
  { title: 'Malware Scanner', desc: 'Inspect files and extracted malware features.', path: '/scanner', icon: ScanLine, tag: 'FORENSICS' },
  { title: 'Binary Analysis', desc: 'Explore two-class CNN predictions.', path: '/binary', icon: ShieldAlert, tag: 'CLASSIFICATION' },
  { title: 'Family Intelligence', desc: 'Investigate the 57-class family model.', path: '/families', icon: Network, tag: 'INTELLIGENCE' },
  { title: 'GAN Training', desc: 'Explore generative model checkpoints.', path: '/gan', icon: BrainCircuit, tag: 'GENERATIVE AI' },
  { title: 'Generative Replay', desc: 'Explore generated replay experiments.', path: '/replay', icon: Database, tag: 'REPLAY MEMORY' },
  { title: 'Model Performance', desc: 'Inspect evaluation and model metrics.', path: '/performance', icon: Activity, tag: 'EVALUATION' }
]

const nodes = [
  { x: 100, y: 62, name: 'XTRAT', color: '#ff647c' },
  { x: 235, y: 36, name: 'RAMNIT', color: '#ffb45e' },
  { x: 360, y: 83, name: 'ZBOT', color: '#48e6dd' },
  { x: 155, y: 175, name: 'ZUSY', color: '#a98aff' },
  { x: 300, y: 188, name: 'LETHIC', color: '#ff647c' },
  { x: 430, y: 160, name: 'MODEL', color: '#48e6dd' }
]

function NetworkMap() {
  const edges = [[0,1],[0,3],[1,2],[1,4],[2,4],[2,5],[3,4],[4,5]]
  return (
    <svg className="threat-network-svg" viewBox="0 0 500 230" role="img" aria-label="Illustrative malware family network">
      {edges.map(([a,b],i) => (
        <line key={i}
          x1={nodes[a].x} y1={nodes[a].y}
          x2={nodes[b].x} y2={nodes[b].y}
          stroke="#34536b" strokeWidth="1.2" strokeDasharray="5 6"
          className="network-edge"
        />
      ))}
      {nodes.map((node,i) => (
        <g key={node.name} className="network-node">
          <circle cx={node.x} cy={node.y} r="17" fill={node.color} opacity=".10"/>
          <circle cx={node.x} cy={node.y} r="7" fill={node.color}/>
          <circle cx={node.x} cy={node.y} r="13" fill="none" stroke={node.color} opacity=".55" className="network-ring"/>
          <text x={node.x} y={node.y+31} textAnchor="middle" fill="#9aacc2" fontSize="9" fontFamily="monospace">{node.name}</text>
        </g>
      ))}
    </svg>
  )
}

function ThreatRadar() {
  return (
    <div className="malcl-radar">
      <div className="radar-cross radar-cross-h"/>
      <div className="radar-cross radar-cross-v"/>
      <div className="radar-ring radar-ring-1"/>
      <div className="radar-ring radar-ring-2"/>
      <div className="radar-ring radar-ring-3"/>
      <div className="radar-sweep"/>
      <span className="radar-point point-a"/>
      <span className="radar-point point-b"/>
      <span className="radar-point point-c"/>
      <div className="radar-centre"><ShieldCheck size={28}/></div>
      <span className="radar-label radar-label-top">SIGNAL MONITOR</span>
      <span className="radar-label radar-label-bottom">VISUAL SIMULATION</span>
    </div>
  )
}

export default function Dashboard() {
  return (
    <div className="page-content malcl-command">

      <header className="command-header">
        <div>
          <div className="command-kicker"><span className="online-dot"/> MALCL / CYBER THREAT RESEARCH SYSTEM</div>
          <h1 className="malcl-project-title">Mal<span>CL</span></h1>
          <p>AI-powered Malware Classification and Continual Learning Research</p>
        </div>
        <div className="command-status">
          <div className="command-status-icon"><Radar size={20}/></div>
          <div><small>RESEARCH ENGINE</small><strong>LOCAL ENVIRONMENT</strong></div>
          <span className="online-dot"/>
        </div>
      </header>

      <div className="command-strip">
        <span><CircleDot size={13}/> SYSTEM STATUS</span>
        <b>MODEL ASSETS AVAILABLE</b>
        <span className="strip-divider"/>
        <span><Cpu size={13}/> APPLE MPS</span>
        <span className="strip-divider"/>
        <span><Fingerprint size={13}/> 2,381 FEATURE INPUTS</span>
        <span className="demo-label">SIMULATED THREAT VISUALS</span>
      </div>

      <section className="operations-grid">

        <div className="command-panel radar-panel">
          <div className="cyber-panel-heading">
            <div>
              <span className="panel-code">01 / SIGNAL INTELLIGENCE</span>
              <h2>Threat radar</h2>
              <p>Animated visual representation of a monitoring field</p>
            </div>
            <Radar size={19}/>
          </div>
          <ThreatRadar/>
          <div className="radar-footer">
            <span><i className="legend-dot red-dot"/> HIGH</span>
            <span><i className="legend-dot amber-dot"/> MEDIUM</span>
            <span><i className="legend-dot cyan-dot"/> MODEL NODE</span>
          </div>
        </div>

        <div className="command-panel incident-panel">
          <div className="cyber-panel-heading">
            <div>
              <span className="panel-code">02 / EVENT STREAM</span>
              <h2>Investigation feed</h2>
              <p>Illustrative events — not live detections</p>
            </div>
            <span className="feed-indicator"><span/> DEMO</span>
          </div>

          <div className="incident-list">
            {incidents.map((item) => (
              <div className="incident-item" key={item.id}>
                <div className={`incident-symbol ${item.level.toLowerCase()}`}>
                  {item.level === 'HIGH' ? <Bug size={16}/> : item.level === 'MEDIUM' ? <ShieldAlert size={16}/> : <Activity size={16}/>}
                </div>
                <div className="incident-copy">
                  <strong>{item.name}</strong>
                  <small>{item.id} · {item.type}</small>
                </div>
                <div className="incident-meta">
                  <span className={`severity ${item.level.toLowerCase()}`}>{item.level}</span>
                  <small>{item.time}</small>
                </div>
              </div>
            ))}
          </div>

          <Link to="/scanner" className="incident-action">
            Open forensic scanner <ArrowUpRight size={15}/>
          </Link>
        </div>
      </section>

      <section className="intelligence-grid">

        <div className="command-panel network-panel">
          <div className="cyber-panel-heading">
            <div>
              <span className="panel-code">03 / RELATIONSHIP ANALYSIS</span>
              <h2>Malware intelligence network</h2>
              <p>Illustrative node connections representing the family intelligence concept</p>
            </div>
            <Network size={19}/>
          </div>
          <NetworkMap/>
          <div className="network-footer">
            <span><b>57</b> configured family classes</span>
            <Link to="/families">Explore family intelligence <ChevronRight size={14}/></Link>
          </div>
        </div>

        <div className="command-panel model-panel">
          <div className="cyber-panel-heading">
            <div>
              <span className="panel-code">04 / MODEL INTELLIGENCE</span>
              <h2>Inference systems</h2>
              <p>Existing local model configuration</p>
            </div>
            <BrainCircuit size={19}/>
          </div>

          <div className="model-stack">
            <div className="model-stack-item">
              <div className="model-stack-icon"><BrainCircuit size={18}/></div>
              <div><strong>Family CNN</strong><small>57 output classes</small></div>
              <span className="model-ready">AVAILABLE</span>
            </div>
            <div className="model-stack-item">
              <div className="model-stack-icon purple-model"><ShieldCheck size={18}/></div>
              <div><strong>Binary CNN</strong><small>2 output classes</small></div>
              <span className="model-ready">AVAILABLE</span>
            </div>
            <div className="model-stack-item">
              <div className="model-stack-icon blue-model"><Cpu size={18}/></div>
              <div><strong>Compute engine</strong><small>Apple MPS available</small></div>
              <span className="model-ready">READY</span>
            </div>
          </div>

          <div className="feature-signature">
            <div className="signature-top"><span>FEATURE SIGNATURE</span><Fingerprint size={16}/></div>
            <strong>2,381</strong>
            <small>Input dimensions used by the CNN models</small>
            <div className="signature-bars">
              {Array.from({length:34},(_,i)=><i key={i} style={{height:`${12+((i*17+7)%35)}px`}}/>)}
            </div>
          </div>
        </div>
      </section>

      <section className="dataset-command">
        <div className="dataset-command-title">
          <div><span className="panel-code">05 / RESEARCH ASSETS</span><h2>Research inventory</h2></div>
          <Database size={19}/>
        </div>
        <div className="inventory-grid">
          <div><span>FAMILY TEST SAMPLES</span><strong>8,443</strong><small>Processed test dataset</small></div>
          <div><span>BINARY TEST SAMPLES</span><strong>2,000</strong><small>Processed test dataset</small></div>
          <div><span>FAMILY CLASSES</span><strong>57</strong><small>Configured output labels</small></div>
          <div><span>FEATURE DIMENSIONS</span><strong>2,381</strong><small>Model input size</small></div>
        </div>
      </section>

      <section className="research-modules">
        <div className="dataset-command-title">
          <div><span className="panel-code">06 / WORKSPACES</span><h2>Cyber research modules</h2></div>
          <Terminal size={19}/>
        </div>
        <div className="cyber-module-grid">
          {modules.map((m,i) => (
            <Link to={m.path} className="cyber-module-card" key={m.path}>
              <div className="cyber-module-top">
                <span>0{i+1}</span><m.icon size={21}/>
              </div>
              <small>{m.tag}</small>
              <h3>{m.title}</h3>
              <p>{m.desc}</p>
              <div className="cyber-module-open">ENTER WORKSPACE <ArrowUpRight size={14}/></div>
            </Link>
          ))}
        </div>
      </section>

      <footer className="command-footer">
        <span><Zap size={13}/> MALCL RESEARCH ENVIRONMENT</span>
        <span>LOCAL MODEL CONFIGURATION · THREAT VISUALS ARE DEMONSTRATIONS</span>
      </footer>
    </div>
  )
}
