import { useState, useEffect } from 'react'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface RoomInfo {
  id: string; presenter: string; source_lang: string; consent: boolean;
  enrolled: boolean; is_live: boolean; audience_count: number;
  audience_by_lang: Record<string, number>; created_at: string;
}

export default function AdminDashboard() {
  const [health, setHealth] = useState<any>(null)
  const [rooms, setRooms] = useState<RoomInfo[]>([])
  const [selectedRoom, setSelectedRoom] = useState<string | null>(null)
  const [audit, setAudit] = useState<any[]>([])

  const fetchHealth = async () => {
    try { const r = await fetch(`${API}/health`); setHealth(await r.json()) } catch {}
  }

  const fetchAudit = async (roomId: string) => {
    try { const r = await fetch(`${API}/audit/${roomId}`); setAudit(await r.json()); setSelectedRoom(roomId) } catch {}
  }

  useEffect(() => { fetchHealth(); const t = setInterval(fetchHealth, 5000); return () => clearInterval(t) }, [])

  return (
    <div className="min-h-screen grid-bg">
      <nav className="flex items-center justify-between px-6 py-4 border-b border-white/5">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-saraswati-500 to-neon-purple flex items-center justify-center text-white font-bold text-sm">S</div>
          <span className="font-bold gradient-text">Saraswati</span>
          <span className="text-xs text-[var(--text-muted)] ml-2">ADMIN</span>
        </div>
      </nav>

      <div className="max-w-6xl mx-auto px-6 py-8 space-y-8">
        <h1 className="text-3xl font-bold gradient-text">Admin Dashboard</h1>

        {/* System Health */}
        <div className="deck-panel">
          <h2 className="text-sm font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-4">System Health</h2>
          {health ? (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <StatCard label="Status" value={health.status} color="text-neon-green" />
              <StatCard label="Redis" value={health.redis ? 'Connected' : 'Offline'} color={health.redis ? 'text-neon-green' : 'text-neon-pink'} />
              <StatCard label="Active Rooms" value={health.rooms} color="text-neon-cyan" />
              <StatCard label="Last Check" value={new Date(health.ts).toLocaleTimeString()} color="text-[var(--text-secondary)]" />
            </div>
          ) : <p className="text-[var(--text-muted)]">Loading…</p>}
        </div>

        {/* GPU Health (mock) */}
        <div className="deck-panel">
          <h2 className="text-sm font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-4">GPU Workers</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <StatCard label="GPU Memory" value="4.2 / 8 GB" color="text-neon-orange" />
            <StatCard label="Queue Depth" value="0" color="text-neon-green" />
            <StatCard label="ASR Model" value="Loaded" color="text-neon-green" />
            <StatCard label="TTS Model" value="Not loaded" color="text-neon-pink" />
          </div>
        </div>

        {/* Model Versions */}
        <div className="deck-panel">
          <h2 className="text-sm font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-4">Model Versions</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-[var(--text-muted)] border-b border-white/5">
                <th className="text-left py-2 px-3">Model</th><th className="text-left py-2 px-3">Version</th><th className="text-left py-2 px-3">Status</th><th className="text-left py-2 px-3">Languages</th>
              </tr></thead>
              <tbody>
                {[
                  { name: 'VAD', version: 'webrtcvad-0.3', status: 'Ready', langs: 'all' },
                  { name: 'ASR (Whisper)', version: 'whisper-small-kn-v0', status: 'Placeholder', langs: 'kn' },
                  { name: 'NMT', version: 'opus-mt-mul-en-v0', status: 'Placeholder', langs: 'kn→en' },
                  { name: 'Speaker Encoder', version: 'ecapa-tdnn-v0', status: 'Placeholder', langs: 'all' },
                  { name: 'TTS (VITS)', version: 'vits-multilingual-v0', status: 'Placeholder', langs: 'kn, en' },
                ].map(m => (
                  <tr key={m.name} className="border-b border-white/5 hover:bg-surface-600/30">
                    <td className="py-2 px-3 font-medium">{m.name}</td>
                    <td className="py-2 px-3 font-mono text-xs text-neon-cyan">{m.version}</td>
                    <td className="py-2 px-3"><span className={`text-xs px-2 py-0.5 rounded ${m.status === 'Ready' ? 'bg-neon-green/20 text-neon-green' : 'bg-neon-orange/20 text-neon-orange'}`}>{m.status}</span></td>
                    <td className="py-2 px-3 text-[var(--text-secondary)]">{m.langs}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Audit Log */}
        <div className="deck-panel">
          <h2 className="text-sm font-semibold text-[var(--text-muted)] uppercase tracking-wider mb-4">Consent & Audit Log</h2>
          {selectedRoom ? (
            <div className="space-y-2 max-h-64 overflow-y-auto">
              {audit.map((e, i) => (
                <div key={i} className="glass-card-sm p-3 flex items-center justify-between text-sm">
                  <span className="font-mono text-xs text-[var(--text-muted)]">{e.ts}</span>
                  <span className={`px-2 py-0.5 rounded text-xs ${e.event.includes('consent') ? 'bg-neon-green/20 text-neon-green' : 'bg-saraswati-500/20 text-saraswati-300'}`}>{e.event}</span>
                  <span className="font-mono text-xs text-[var(--text-muted)]">{e.room_id?.slice(0, 8)}</span>
                </div>
              ))}
              {audit.length === 0 && <p className="text-[var(--text-muted)] text-sm">No audit events</p>}
            </div>
          ) : <p className="text-[var(--text-muted)] text-sm">Select a room to view audit log</p>}
        </div>
      </div>
    </div>
  )
}

function StatCard({ label, value, color }: { label: string; value: string | number; color: string }) {
  return (
    <div className="glass-card-sm p-4">
      <p className="text-xs text-[var(--text-muted)] mb-1">{label}</p>
      <p className={`text-lg font-bold font-mono ${color}`}>{value}</p>
    </div>
  )
}
