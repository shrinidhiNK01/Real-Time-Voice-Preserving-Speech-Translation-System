import { useState, useEffect, useRef } from 'react'
import Link from 'next/link'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'
const LANGUAGES = [
  { code: 'kn', label: 'Kannada', flag: '🇮🇳' },
  { code: 'hi', label: 'Hindi', flag: '🇮🇳' },
  { code: 'en', label: 'English', flag: '🇬🇧' },
  { code: 'ta', label: 'Tamil', flag: '🇮🇳' },
  { code: 'te', label: 'Telugu', flag: '🇮🇳' },
]

export default function JoinRoom() {
  const [roomCode, setRoomCode] = useState('')
  const [joined, setJoined] = useState(false)
  const [targetLang, setTargetLang] = useState('en')
  const [volume, setVolume] = useState(75)
  const [isMuted, setIsMuted] = useState(false)
  const [caption, setCaption] = useState('')
  const [translatedCaption, setTranslatedCaption] = useState('')
  const [latency, setLatency] = useState(0)
  const [wsStatus, setWsStatus] = useState<'disconnected' | 'connected'>('disconnected')
  const [accessibilityMode, setAccessibilityMode] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const nextPlayTimeRef = useRef<number>(0)

  const handleJoin = async () => {
    if (!roomCode.trim()) return
    try {
      await fetch(`${API}/rooms/${roomCode}/join`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ audience_name: 'Audience', target_language: targetLang }) })
      setJoined(true)
      
      // Initialize AudioContext
      const ctx = new window.AudioContext({ sampleRate: 16000 })
      audioCtxRef.current = ctx
      nextPlayTimeRef.current = ctx.currentTime

      // Connect WS
      const ws = new WebSocket(`${(process.env.NEXT_PUBLIC_WS_URL || 'ws://localhost:8000').replace('http', 'ws')}/ws/${roomCode}/listen`)
      ws.onopen = () => {
        setWsStatus('connected')
        ws.send(JSON.stringify({ type: 'switch_language', lang: targetLang }))
      }
      ws.onclose = () => setWsStatus('disconnected')
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data)
        if (msg.type === 'caption') setCaption(msg.original || '')
        if (msg.type === 'translated_caption') {
          if (msg.language === targetLang) setTranslatedCaption(msg.text || '')
        }
        if (msg.type === 'latency') setLatency(msg.total || 0)
        
        // Play audio
        if (msg.type === 'translated_audio' && msg.language === targetLang) {
          const binaryString = window.atob(msg.audio_b64)
          const bytes = new Uint8Array(binaryString.length)
          for (let i = 0; i < binaryString.length; i++) {
            bytes[i] = binaryString.charCodeAt(i)
          }
          const pcmData = new Float32Array(bytes.buffer)
          
          if (audioCtxRef.current && !isMuted) {
            const audioBuffer = audioCtxRef.current.createBuffer(1, pcmData.length, msg.sample_rate || 16000)
            audioBuffer.copyToChannel(pcmData, 0)
            
            const source = audioCtxRef.current.createBufferSource()
            source.buffer = audioBuffer
            
            const gainNode = audioCtxRef.current.createGain()
            gainNode.gain.value = volume / 100
            source.connect(gainNode)
            gainNode.connect(audioCtxRef.current.destination)
            
            // Queue audio continuously
            const startTime = Math.max(nextPlayTimeRef.current, audioCtxRef.current.currentTime)
            source.start(startTime)
            nextPlayTimeRef.current = startTime + audioBuffer.duration
          }
        }
      }
      wsRef.current = ws
    } catch (e) { console.error(e) }
  }

  const switchLanguage = (code: string) => {
    setTargetLang(code)
    // In real implementation, this would tell the backend to switch the audio track
  }

  useEffect(() => { 
    return () => { 
      wsRef.current?.close() 
      audioCtxRef.current?.close()
    } 
  }, [])

  const latencyClass = latency < 2000 ? 'latency-good' : latency < 4000 ? 'latency-warn' : 'latency-bad'
  const textSize = accessibilityMode ? 'text-xl' : 'text-base'

  if (!joined) {
    return (
      <div className="min-h-screen grid-bg flex items-center justify-center">
        <div className="fixed inset-0 pointer-events-none">
          <div className="absolute top-[-200px] right-[-100px] w-[500px] h-[500px] rounded-full bg-neon-purple/10 blur-[120px]" />
          <div className="absolute bottom-[-200px] left-[-100px] w-[600px] h-[600px] rounded-full bg-saraswati-600/10 blur-[120px]" />
        </div>
        <div className="glass-card p-10 max-w-md w-full text-center animate-slide-up relative z-10">
          <div className="text-4xl mb-4">🎧</div>
          <h1 className="text-2xl font-bold mb-2">Join Live Room</h1>
          <p className="text-[var(--text-secondary)] text-sm mb-6">Enter the room code shared by the presenter</p>
          <input
            type="text" placeholder="Enter room code…" value={roomCode} onChange={e => setRoomCode(e.target.value)}
            className="w-full px-4 py-3 rounded-xl bg-surface-700 border border-white/10 text-white font-mono text-center text-lg focus:outline-none focus:border-saraswati-500 mb-4"
          />
          <div className="mb-6">
            <label className="text-sm text-[var(--text-secondary)] mb-2 block">Select Your Language</label>
            <div className="flex flex-wrap gap-2 justify-center">
              {LANGUAGES.map(l => (
                <button key={l.code} onClick={() => setTargetLang(l.code)} className={`lang-pill ${targetLang === l.code ? 'active' : ''}`}>{l.flag} {l.label}</button>
              ))}
            </div>
          </div>
          <button onClick={handleJoin} disabled={!roomCode.trim()} className="btn-primary w-full">Join Room</button>
          <Link href="/" className="text-sm text-[var(--text-muted)] mt-4 block hover:text-white transition-colors">← Back to Home</Link>
        </div>
      </div>
    )
  }

  // ── JOINED / LISTENING VIEW ──
  return (
    <div className="min-h-screen grid-bg">
      <nav className="flex items-center justify-between px-6 py-4 border-b border-white/5">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-saraswati-500 to-neon-purple flex items-center justify-center text-white font-bold text-sm">S</div>
          <span className="font-bold gradient-text">Saraswati</span>
          <span className="text-xs text-[var(--text-muted)] ml-2">AUDIENCE</span>
        </div>
        <div className="flex items-center gap-4">
          <span className={`latency-badge ${latencyClass}`}>{latency.toFixed(0)} ms</span>
          <div className={`w-2 h-2 rounded-full ${wsStatus === 'connected' ? 'bg-neon-green' : 'bg-neon-pink'}`} />
        </div>
      </nav>

      <div className="max-w-4xl mx-auto px-6 py-8 space-y-6">
        {/* Language selector */}
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-sm text-[var(--text-muted)]">Listening in:</span>
          {LANGUAGES.map(l => (
            <button key={l.code} onClick={() => switchLanguage(l.code)} className={`lang-pill text-sm ${targetLang === l.code ? 'active' : ''}`}>{l.flag} {l.label}</button>
          ))}
        </div>

        {/* Audio controls deck */}
        <div className="deck-panel">
          <div className="flex items-center justify-between flex-wrap gap-4">
            {/* Waveform */}
            <div className="flex items-end gap-[2px] h-12">
              {Array.from({ length: 32 }).map((_, i) => (
                <div key={i} className="waveform-bar" style={{ animationDelay: `${i * 0.06}s` }} />
              ))}
            </div>
            {/* Volume & mute */}
            <div className="flex items-center gap-4">
              <button onClick={() => setIsMuted(!isMuted)} className={`w-10 h-10 rounded-xl flex items-center justify-center border transition-all ${isMuted ? 'bg-neon-pink/20 border-neon-pink text-neon-pink' : 'border-white/10 text-white hover:border-saraswati-500'}`}>
                {isMuted ? '🔇' : '🔊'}
              </button>
              <div className="w-48">
                <input type="range" min={0} max={100} value={isMuted ? 0 : volume} onChange={e => { setVolume(+e.target.value); setIsMuted(false) }} />
              </div>
              <span className="font-mono text-xs text-neon-cyan w-10 text-right">{isMuted ? 0 : volume}%</span>
            </div>
            {/* Accessibility */}
            <button onClick={() => setAccessibilityMode(!accessibilityMode)} className={`btn-outline text-xs ${accessibilityMode ? 'border-neon-green text-neon-green' : ''}`}>
              ♿ {accessibilityMode ? 'ON' : 'OFF'}
            </button>
          </div>
        </div>

        {/* Captions */}
        <div className="space-y-4">
          <div>
            <label className="text-xs text-[var(--text-muted)] mb-1 block uppercase tracking-wider">Original Speech</label>
            <div className={`caption-strip ${textSize}`}>{caption || <span className="text-[var(--text-muted)]">Waiting for presenter…</span>}</div>
          </div>
          <div>
            <label className="text-xs text-[var(--text-muted)] mb-1 block uppercase tracking-wider">Translated — {LANGUAGES.find(l => l.code === targetLang)?.label}</label>
            <div className={`caption-strip ${textSize} text-neon-cyan`}>{translatedCaption || <span className="text-[var(--text-muted)]">—</span>}</div>
          </div>
        </div>

        {/* Latency / status footer */}
        <div className="glass-card-sm p-4 flex items-center justify-between text-xs text-[var(--text-muted)]">
          <span>Room: <span className="font-mono text-white">{roomCode.slice(0, 8)}</span></span>
          <span>Status: <span className={wsStatus === 'connected' ? 'text-neon-green' : 'text-neon-pink'}>{wsStatus}</span></span>
          <span>Latency: <span className={`font-mono ${latencyClass.replace('latency-', 'text-neon-')}`}>{latency.toFixed(0)} ms</span></span>
          <button className="text-neon-orange hover:text-white transition-colors">🚩 Report</button>
        </div>
      </div>
    </div>
  )
}
