import { useState } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import Sidebar from './components/Sidebar'
import Topbar from './components/Topbar'
import Dashboard from './pages/Dashboard'
import ModulePage from './pages/ModulePage'
import ModelPerformance from './pages/ModelPerformance'
import GenerativeReplay from './pages/GenerativeReplay'
import ContinualLearning from './pages/ContinualLearning'
import Login from './pages/Login'
import MalwareScanner from './pages/MalwareScanner'
import PredictionHistory from './pages/PredictionHistory'
import About from './pages/About'

function Workspace({ onLogout }) {
  const [sidebarCollapsed, setSidebarCollapsed] = useState(
    () => window.innerWidth <= 760
  )

  const toggleSidebar = () => {
    setSidebarCollapsed(prev => !prev)
  }

  return (
    <div className={`app-shell ${sidebarCollapsed ? 'sidebar-collapsed' : 'sidebar-expanded'}`}>
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggle={toggleSidebar}
      />

      <main className="main-area">
        <Topbar onLogout={onLogout}/>

        <Routes>
          <Route path="/" element={<Dashboard/>}/>
          <Route path="/scanner" element={<MalwareScanner/>}/>
          <Route path="/binary" element={<ModulePage/>}/>
          <Route path="/families" element={<ModulePage/>}/>
          <Route path="/datasets" element={<ModulePage/>}/>
          <Route path="/gan" element={<ModulePage/>}/>
          <Route path="/replay" element={<GenerativeReplay/>}/>
          <Route path="/continual" element={<ContinualLearning/>}/>
          <Route path="/performance" element={<ModelPerformance/>}/>
          <Route path="/history" element={<PredictionHistory/>}/>
          <Route path="/about" element={<About/>}/>
          <Route path="*" element={<Navigate to="/" replace/>}/>
        </Routes>
      </main>
    </div>
  )
}

export default function App() {
  const [authenticated, setAuthenticated] = useState(false)

  if (!authenticated) {
    return (
      <Login
        onLogin={(username, password) => {
          if (username.trim() && password.trim()) {
            setAuthenticated(true)
          }
        }}
      />
    )
  }

  return <Workspace onLogout={() => setAuthenticated(false)}/>
}
