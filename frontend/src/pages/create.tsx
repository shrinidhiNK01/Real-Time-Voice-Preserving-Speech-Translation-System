import { useState, useRef, useEffect, useCallback } from 'react'
import { useRouter } from 'next/router'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'
const LANGUAGES = [
  { code: 'kn', label: 'Kannada', flag: '🇮🇳' },
  { code: 'hi', label: 'Hindi', flag: '🇮🇳' },
  { code: 'en', label: 'English', flag: '🇬🇧' },
  { code: 'ta', label: 'Tamil', flag: '🇮🇳' },
  { code: 'te', label: 'Telugu', flag: '🇮🇳' },
]

type Step = 'consent' | 'enroll' | 'configure' | 'live'

export default function CreateRoom() {
  const router = useRouter()
  const [step, setStep] = useState<Step>('consent')
  const [roomId, setRoomId] = useState('')
  const [token, setToken] = useState('')
  const [srcLang, setSrcLang] = useState('kn')
  const [isRecording, setIsRecording] = useState(false)
  const [isLive, setIsLive] = useState(false)
  const [isPaused, setIsPaused] = useState(false)
  const [volume, setVolume] = useState(80)
  const [gain, setGain] = useState(50)
  const [micLevel, setMicLevel] = useState(0)
  const [enrollProgress, setEnrollProgress] = useState(0)
  const [caption, setCaption] = useState('')
  const [latency, setLatency] = useState({ vad: 0, asr: 0, nmt: 0, tts: 0, total: 0 })
  const [audienceCount, setAudienceCount] = useState<Record<string, number>>({})
  const [wsStatus, setWsStatus] = useState<'connecting' | 'connected' | 'disconnected'>('disconnected')

  const mediaStreamRef = useRef<MediaStream | null>(null)
  const analyserRef = useRef<AnalyserNode | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const animFrameRef = useRef<number>(0)
  const enrollTimerRef = useRef<NodeJS.Timeout | null>(null)

  // Mic level animation
  const updateMicLevel = useCallback(() => {
    if (analyserRef.current) {
      const data = new Uint8Array(analyserRef.current.fftSize)
      analyserRef.current.getByteTimeDomainData(data)
      let sum = 0
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128
        sum += v * v
      }
      setMicLevel(Math.sqrt(sum / data.length) * 100)
    }
    animFrameRef.current = requestAnimationFrame(updateMicLevel)
  }, [])

  const processorRef = useRef<ScriptProcessorNode | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)

  const startMic = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 16000 } })
      mediaStreamRef.current = stream
      const ctx = new window.AudioContext({ sampleRate: 16000 })
      audioCtxRef.current = ctx
      const src = ctx.createMediaStreamSource(stream)
      const analyser = ctx.createAnalyser()
      analyser.fftSize = 512
      src.connect(analyser)
      analyserRef.current = analyser
      updateMicLevel()

      // Setup processor for streaming
      const processor = ctx.createScriptProcessor(4096, 1, 1)
      src.connect(processor)
      processor.connect(ctx.destination) // Required for chrome to process
      processorRef.current = processor

    } catch (e) { console.error('Mic error', e) }
  }

  const stopMic = () => {
    if (processorRef.current) {
      processorRef.current.disconnect()
      processorRef.current.onaudioprocess = null
    }
    if (audioCtxRef.current) audioCtxRef.current.close()
    mediaStreamRef.current?.getTracks().forEach(t => t.stop())
    cancelAnimationFrame(animFrameRef.current)
    setMicLevel(0)
  }

  // Create room
  const handleConsent = async () => {
    const res = await fetch(`${API}/rooms`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ presenter_name: 'Presenter', source_language: srcLang }) })
    const data = await res.json()
    setRoomId(data.room_id)
    setToken(data.access_token)
    await fetch(`${API}/rooms/${data.room_id}/consent`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ consent_given: true }) })
    await startMic()
    setStep('enroll')
  }

  // Enrollment (15-30s recording)
  const enrollmentChunksRef = useRef<Float32Array[]>([])
  
  const startEnrollment = () => {
    setIsRecording(true)
    setEnrollProgress(0)
    enrollmentChunksRef.current = []
    
    if (processorRef.current) {
      processorRef.current.onaudioprocess = (e) => {
        const inputData = e.inputBuffer.getChannelData(0)
        enrollmentChunksRef.current.push(new Float32Array(inputData))
      }
    }

    let p = 0
    enrollTimerRef.current = setInterval(() => {
      p += 100 / 200 // 20s total
      setEnrollProgress(Math.min(p, 100))
      if (p >= 100) {
        stopEnrollment()
      }
    }, 100)
  }

  const stopEnrollment = () => {
    if (enrollTimerRef.current) clearInterval(enrollTimerRef.current)
    setIsRecording(false)
    if (processorRef.current) processorRef.current.onaudioprocess = null
    
    // Concatenate chunks and send
    if (enrollmentChunksRef.current.length > 0) {
      const totalLen = enrollmentChunksRef.current.reduce((acc, val) => acc + val.length, 0)
      const fullAudio = new Float32Array(totalLen)
      let offset = 0
      for (const chunk of enrollmentChunksRef.current) {
        fullAudio.set(chunk, offset)
        offset += chunk.length
      }
      
      const uint8 = new Uint8Array(fullAudio.buffer)
      let b64 = ''
      for (let i = 0; i < uint8.length; i++) {
        b64 += String.fromCharCode(uint8[i])
      }
      b64 = window.btoa(b64)
      
      fetch(`${API}/rooms/${roomId}/enroll`, { 
        method: 'POST', 
        headers: { 'Content-Type': 'application/json' }, 
        body: JSON.stringify({ data: b64 }) 
      })
    }
    setStep('configure')
  }

  // WebSocket for live streaming
  const connectWs = () => {
    const wsUrl = `${(process.env.NEXT_PUBLIC_WS_URL || 'ws://localhost:8000').replace('http', 'ws')}/ws/${roomId}/audio`
    const ws = new WebSocket(wsUrl)
    ws.onopen = () => {
      setWsStatus('connected')
      if (processorRef.current) {
        processorRef.current.onaudioprocess = (e) => {
          if (!isPaused && ws.readyState === WebSocket.OPEN) {
            const inputData = e.inputBuffer.getChannelData(0)
            const uint8 = new Uint8Array(inputData.buffer)
            let b64 = ''
            for (let i = 0; i < uint8.length; i++) {
              b64 += String.fromCharCode(uint8[i])
            }
            ws.send(JSON.stringify({ type: 'audio_frame', data: window.btoa(b64) }))
          }
        }
      }
    }
    ws.onclose = () => setWsStatus('disconnected')
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data)
      if (msg.type === 'caption') setCaption(msg.original)
      if (msg.type === 'translated_caption') {
        // Here we could handle multilingual caption UI. Just updating English for demo.
        if (msg.language === 'en') setCaption(msg.text)
      }
      if (msg.type === 'latency') setLatency(msg)
      if (msg.type === 'heartbeat') setAudienceCount(msg.audience_counts || {})
    }
    wsRef.current = ws
  }

  const goLive = () => {
    setIsLive(true)
    setStep('live')
    connectWs()
  }

  useEffect(() => { return () => { stopMic(); wsRef.current?.close() } }, [])

  const latencyClass = (ms: number) => ms < 500 ? 'latency-good' : ms < 2000 ? 'latency-warn' : 'latency-bad'

  // ───── RENDER ─────
  return (
    <div className="min-h-screen grid-bg">
      {/* Top bar */}
      <nav className="flex items-center justify-between px-6 py-4 border-b border-white/5">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-saraswati-500 to-neon-purple flex items-center justify-center text-white font-bold text-sm">S</div>
          <span className="font-bold gradient-text">Saraswati</span>
          <span className="text-xs text-[var(--text-muted)] ml-2">PRESENTER</span>
        </div>
        <div className="flex items-center gap-4">
          {roomId && <span className="font-mono text-xs text-[var(--text-muted)]">Room: {roomId.slice(0, 8)}…</span>}
          {isLive && <div className="flex items-center gap-2"><div className="live-dot" /><span className="text-neon-pink text-sm font-semibold">LIVE</span></div>}
        </div>
      </nav>

      <div className="max-w-6xl mx-auto px-6 py-8">
        {/* ── STEP: CONSENT ── */}
        {step === 'consent' && (
          <div className="flex items-center justify-center min-h-[70vh]">
            <div className="glass-card p-10 max-w-lg w-full text-center animate-slide-up">
              <div className="text-4xl mb-4">🎙️</div>
              <h1 className="text-2xl font-bold mb-4">Start Broadcasting</h1>
              <p className="text-[var(--text-secondary)] mb-6 text-sm leading-relaxed">By proceeding, you give explicit consent to capture, process, and synthesize your voice for real-time translation. Temporary audio is automatically deleted after session ends.</p>
              <div className="mb-6">
                <label className="text-sm text-[var(--text-secondary)] mb-2 block">Source Language</label>
                <div className="flex flex-wrap gap-2 justify-center">
                  {LANGUAGES.map(l => (
                    <button key={l.code} onClick={() => setSrcLang(l.code)} className={`lang-pill ${srcLang === l.code ? 'active' : ''}`}>{l.flag} {l.label}</button>
                  ))}
                </div>
              </div>
              <button onClick={handleConsent} className="btn-primary w-full">I Consent — Create Room</button>
            </div>
          </div>
        )}

        {/* ── STEP: ENROLLMENT ── */}
        {step === 'enroll' && (
          <div className="flex items-center justify-center min-h-[70vh]">
            <div className="glass-card p-10 max-w-lg w-full text-center animate-slide-up">
              <div className="text-4xl mb-4">🗣️</div>
              <h1 className="text-2xl font-bold mb-2">Speaker Enrollment</h1>
              <p className="text-[var(--text-secondary)] mb-6 text-sm">Speak naturally for 15–30 seconds. This captures your voice identity for translation synthesis.</p>
              {/* VU meter */}
              <div className="flex items-end justify-center gap-1 h-16 mb-6">
                {Array.from({ length: 20 }).map((_, i) => {
                  const h = Math.max(4, (micLevel / 100) * 60 * Math.sin((i / 20) * Math.PI))
                  return <div key={i} className="vu-bar" style={{ height: `${h}px`, background: h > 40 ? 'var(--accent-pink)' : h > 20 ? 'var(--accent-orange)' : 'var(--accent-green)' }} />
                })}
              </div>
              {/* Progress bar */}
              <div className="w-full h-2 rounded-full bg-surface-600 mb-6 overflow-hidden">
                <div className="h-full rounded-full bg-gradient-to-r from-saraswati-500 to-neon-purple transition-all duration-100" style={{ width: `${enrollProgress}%` }} />
              </div>
              <p className="text-sm font-mono text-[var(--text-muted)] mb-6">{enrollProgress.toFixed(0)}% — {isRecording ? 'Recording…' : 'Ready'}</p>
              {!isRecording ? (
                <button onClick={startEnrollment} className="btn-primary w-full">Start Recording</button>
              ) : (
                <button onClick={stopEnrollment} className="btn-danger w-full">Stop & Continue</button>
              )}
            </div>
          </div>
        )}

        {/* ── STEP: CONFIGURE ── */}
        {step === 'configure' && (
          <div className="flex items-center justify-center min-h-[70vh]">
            <div className="glass-card p-10 max-w-lg w-full text-center animate-slide-up">
              <div className="text-4xl mb-4">✅</div>
              <h1 className="text-2xl font-bold mb-2">Ready to Go Live</h1>
              <p className="text-[var(--text-secondary)] mb-4 text-sm">Voice enrollment complete. Share the room code with your audience:</p>
              <div className="glass-card-sm p-4 mb-6 font-mono text-lg text-neon-cyan select-all">{roomId}</div>
              <button onClick={goLive} className="btn-primary w-full text-lg">🔴 Go Live</button>
            </div>
          </div>
        )}

        {/* ── STEP: LIVE DJ CONSOLE ── */}
        {step === 'live' && (
          <div className="animate-fade-in space-y-6">
            {/* Top controls row */}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-4">
                <div className="flex items-center gap-2"><div className="live-dot" /><span className="text-neon-pink font-bold">LIVE</span></div>
                <span className={`latency-badge ${latencyClass(latency.total)}`}>{latency.total.toFixed(0)} ms total</span>
              </div>
              <div className="flex gap-3">
                <button onClick={() => setIsPaused(!isPaused)} className="btn-outline text-sm">{isPaused ? '▶ Resume' : '⏸ Pause'}</button>
                <button onClick={() => { setIsLive(false); stopMic(); wsRef.current?.close(); router.push('/') }} className="btn-danger text-sm">⏹ End Session</button>
              </div>
            </div>

            {/* Main deck */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Left deck — Input controls */}
              <div className="deck-panel space-y-6">
                <h3 className="text-sm font-semibold text-[var(--text-muted)] uppercase tracking-wider">Input Deck</h3>
                {/* VU Meter */}
                <div>
                  <label className="text-xs text-[var(--text-muted)] mb-2 block">Microphone Level</label>
                  <div className="flex items-end gap-1 h-20">
                    {Array.from({ length: 32 }).map((_, i) => {
                      const h = Math.max(3, (micLevel / 100) * 80 * Math.sin((i / 32) * Math.PI) + Math.random() * 5)
                      return <div key={i} className="vu-bar flex-1" style={{ height: `${h}px`, background: h > 50 ? '#ff375f' : h > 30 ? '#ff9f0a' : '#30d158' }} />
                    })}
                  </div>
                </div>
                {/* Volume knob */}
                <div>
                  <label className="text-xs text-[var(--text-muted)] mb-2 block">Input Gain</label>
                  <input type="range" min={0} max={100} value={gain} onChange={e => setGain(+e.target.value)} />
                  <div className="text-xs font-mono text-neon-cyan mt-1 text-center">{gain}%</div>
                </div>
                {/* Volume */}
                <div>
                  <label className="text-xs text-[var(--text-muted)] mb-2 block">Monitor Volume</label>
                  <input type="range" min={0} max={100} value={volume} onChange={e => setVolume(+e.target.value)} />
                  <div className="text-xs font-mono text-neon-cyan mt-1 text-center">{volume}%</div>
                </div>
                {/* Source language */}
                <div>
                  <label className="text-xs text-[var(--text-muted)] mb-2 block">Source Language</label>
                  <div className="flex flex-wrap gap-2">
                    {LANGUAGES.map(l => (
                      <button key={l.code} onClick={() => setSrcLang(l.code)} className={`lang-pill text-xs ${srcLang === l.code ? 'active' : ''}`}>{l.label}</button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Center — Captions & waveform */}
              <div className="deck-panel space-y-6">
                <h3 className="text-sm font-semibold text-[var(--text-muted)] uppercase tracking-wider">Live Output</h3>
                {/* Waveform vis */}
                <div className="flex items-end justify-center gap-[2px] h-16">
                  {Array.from({ length: 48 }).map((_, i) => (
                    <div key={i} className="waveform-bar" style={{ animationDelay: `${i * 0.04}s` }} />
                  ))}
                </div>
                {/* Original caption */}
                <div>
                  <label className="text-xs text-[var(--text-muted)] mb-1 block">Original Transcript</label>
                  <div className="caption-strip text-sm">{caption || <span className="text-[var(--text-muted)]">Waiting for speech…</span>}</div>
                </div>
                {/* Translated preview */}
                <div>
                  <label className="text-xs text-[var(--text-muted)] mb-1 block">English Translation</label>
                  <div className="caption-strip text-sm text-neon-cyan">{caption ? 'Hello, let\'s talk about this project... [MOCK]' : <span className="text-[var(--text-muted)]">—</span>}</div>
                </div>
                {/* Room code */}
                <div className="glass-card-sm p-3 text-center">
                  <span className="text-xs text-[var(--text-muted)]">Room Code: </span>
                  <span className="font-mono text-sm text-neon-cyan select-all">{roomId.slice(0, 8)}</span>
                </div>
              </div>

              {/* Right deck — Latency & audience */}
              <div className="deck-panel space-y-6">
                <h3 className="text-sm font-semibold text-[var(--text-muted)] uppercase tracking-wider">Metrics</h3>
                {/* Latency breakdown */}
                <div className="space-y-3">
                  {[
                    { label: 'VAD/Endpoint', val: latency.vad, color: '#30d158' },
                    { label: 'ASR', val: latency.asr, color: '#5c7cfa' },
                    { label: 'Translation', val: latency.nmt, color: '#bf5af2' },
                    { label: 'TTS', val: latency.tts, color: '#ff9f0a' },
                    { label: 'Total E2E', val: latency.total, color: '#00f5ff' },
                  ].map(m => (
                    <div key={m.label}>
                      <div className="flex justify-between text-xs mb-1">
                        <span className="text-[var(--text-secondary)]">{m.label}</span>
                        <span className="font-mono" style={{ color: m.color }}>{m.val.toFixed(0)} ms</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-surface-600 overflow-hidden">
                        <div className="h-full rounded-full transition-all duration-300" style={{ width: `${Math.min((m.val / 5000) * 100, 100)}%`, background: m.color }} />
                      </div>
                    </div>
                  ))}
                </div>
                <div className="divider" />
                {/* Audience by language */}
                <div>
                  <h4 className="text-xs text-[var(--text-muted)] uppercase mb-3">Audience by Language</h4>
                  <div className="space-y-2">
                    {LANGUAGES.map(l => (
                      <div key={l.code} className="flex justify-between items-center text-sm">
                        <span>{l.flag} {l.label}</span>
                        <span className="font-mono text-neon-cyan">{audienceCount[l.code] || 0}</span>
                      </div>
                    ))}
                  </div>
                  <div className="mt-3 text-center">
                    <span className="text-xs text-[var(--text-muted)]">Total: </span>
                    <span className="font-mono text-sm text-white">{Object.values(audienceCount).reduce((a, b) => a + b, 0)}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
