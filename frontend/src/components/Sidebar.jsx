import {
  LayoutDashboard, ScanSearch, BrainCircuit, Network,
  Database, ChartNoAxesCombined, Dna, RefreshCw,
  Activity, History, Settings, Shield, Info,
  ChevronLeft, ChevronRight
} from 'lucide-react'
import { NavLink } from 'react-router-dom'

const groups = [
  {
    label: 'MAIN WORKSPACE',
    items: [
      { name: 'Dashboard', path: '/', icon: LayoutDashboard },
      { name: 'Malware Scanner', path: '/scanner', icon: ScanSearch },
      { name: 'Binary Analysis', path: '/binary', icon: BrainCircuit },
      { name: 'Family Intelligence', path: '/families', icon: Network },
    ]
  },
  {
    label: 'RESEARCH LAB',
    items: [
      { name: 'Dataset Management', path: '/datasets', icon: Database },
      { name: 'GAN Training', path: '/gan', icon: Dna },
      { name: 'Generative Replay', path: '/replay', icon: RefreshCw },
      { name: 'Continual Learning', path: '/continual', icon: Activity },
    ]
  },
  {
    label: 'ANALYTICS',
    items: [
      { name: 'Model Performance', path: '/performance', icon: ChartNoAxesCombined },
      { name: 'Prediction History', path: '/history', icon: History },
    ]
  },
  {
    label: 'INFORMATION',
    items: [
      { name: 'About MalCL', path: '/about', icon: Info },
    ]
  }
]

export default function Sidebar({ collapsed, onToggle }) {
  return (
    <aside className={`sidebar ${collapsed ? 'collapsed' : 'expanded'}`}>
      <div className="sidebar-header">
        <NavLink to="/" className="brand">
          <div className="brand-mark"><Shield size={23}/></div>
          <div className="brand-text">
            <div className="brand-name">Mal<span>CL</span></div>
            <div className="brand-caption">AI SECURITY LAB</div>
          </div>
        </NavLink>

        <button
          className="sidebar-toggle"
          onClick={onToggle}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronRight size={18}/> : <ChevronLeft size={18}/>}
        </button>
      </div>

      <div className="workspace-tag">
        RESEARCH WORKSPACE <span>01</span>
      </div>

      <nav className="side-nav">
        {groups.map(group => (
          <div className="nav-group" key={group.label}>
            <div className="nav-label">{group.label}</div>

            {group.items.map(item => {
              const Icon = item.icon

              return (
                <NavLink
                  key={item.path}
                  to={item.path}
                  end={item.path === '/'}
                  title={collapsed ? item.name : undefined}
                  className={({ isActive }) =>
                    `nav-link ${isActive ? 'active' : ''}`
                  }
                >
                  <Icon size={17}/>
                  <span>{item.name}</span>
                </NavLink>
              )
            })}
          </div>
        ))}
      </nav>

      <div className="sidebar-bottom">
        <div className="system-card">
          <div className="system-heading">
            <span className="online-dot"/> SYSTEM STATUS
          </div>
          <div className="system-value">Research environment ready</div>
          <div className="system-sub">Local model environment</div>
        </div>

        <div className="profile">
          <div className="avatar">M</div>
          <div className="profile-text">
            <strong>MalCL Researcher</strong>
            <small>Workspace account</small>
          </div>
          <Settings size={17}/>
        </div>
      </div>
    </aside>
  )
}
