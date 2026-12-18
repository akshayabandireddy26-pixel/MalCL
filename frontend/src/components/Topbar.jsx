import { Search, Bell, Command, LogOut } from 'lucide-react'
import { useLocation } from 'react-router-dom'

const titles = {
  '/': 'Dashboard',
  '/scanner': 'Malware Scanner',
  '/binary': 'Binary Analysis',
  '/families': 'Family Intelligence',
  '/datasets': 'Dataset Management',
  '/gan': 'GAN Training',
  '/replay': 'Generative Replay',
  '/continual': 'Continual Learning',
  '/performance': 'Model Performance',
  '/history': 'Prediction History'
}

export default function Topbar({ onLogout }) {
  const location = useLocation()

  return (
    <header className="topbar">
      <div className="breadcrumbs">
        <span>MalCL</span>
        <b>/</b>
        <strong>{titles[location.pathname] || 'Workspace'}</strong>
      </div>

      <div className="top-actions">
        <div className="search-box">
          <Search size={16}/>
          <span>Search workspace</span>
          <kbd><Command size={11}/> K</kbd>
        </div>

        <button className="icon-button" aria-label="Notifications">
          <Bell size={18}/>
        </button>

        <div className="top-avatar">MR</div>

        <button
          className="logout-button"
          onClick={onLogout}
          title="Logout"
        >
          <LogOut size={16}/>
          <span>Logout</span>
        </button>
      </div>
    </header>
  )
}
