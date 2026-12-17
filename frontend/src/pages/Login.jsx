import { Shield, LockKeyhole, ArrowRight } from 'lucide-react'
import { useState } from 'react'

export default function Login({onLogin}) {
  const [username,setUsername] = useState('')
  const [password,setPassword] = useState('')

  return (
    <main className="login-screen">
      <div className="login-glow"/>
      <section className="login-card">
        <div className="login-logo"><Shield size={29}/></div>
        <div className="eyebrow">AI SECURITY RESEARCH PLATFORM</div>
        <h1>Welcome to <span>MalCL</span></h1>
        <p>Sign in to access your malware intelligence workspace.</p>
        <label>Username</label>
        <input value={username} onChange={e=>setUsername(e.target.value)} placeholder="Enter username"/>
        <label>Password</label>
        <input type="password" value={password} onChange={e=>setPassword(e.target.value)} placeholder="Enter password"/>
        <button className="primary-button login-button" onClick={()=>onLogin(username,password)}>Enter workspace <ArrowRight size={17}/></button>
        <small><LockKeyhole size={13}/> Demo interface only — authentication is not yet secured.</small>
      </section>
    </main>
  )
}
