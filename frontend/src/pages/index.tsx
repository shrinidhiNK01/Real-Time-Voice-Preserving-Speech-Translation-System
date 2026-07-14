import Link from 'next/link'
import { useState, useEffect } from 'react'

const LANGUAGES = ['Kannada', 'Hindi', 'English', 'Tamil', 'Telugu']

export default function Home() {
  const [activeBar, setActiveBar] = useState(0)

  useEffect(() => {
    const interval = setInterval(() => {
      setActiveBar((prev) => (prev + 1) % 8)
    }, 150)
    return () => clearInterval(interval)
  }, [])

  return (
    <div className="min-h-screen grid-bg relative overflow-hidden">
      {/* Ambient gradient orbs */}
      <div className="fixed inset-0 pointer-events-none">
        <div className="absolute top-[-200px] left-[-100px] w-[600px] h-[600px] rounded-full bg-saraswati-600/10 blur-[120px]" />
        <div className="absolute bottom-[-300px] right-[-200px] w-[700px] h-[700px] rounded-full bg-neon-purple/10 blur-[150px]" />
        <div className="absolute top-[40%] left-[60%] w-[400px] h-[400px] rounded-full bg-neon-cyan/5 blur-[100px]" />
      </div>

      {/* Navbar */}
      <nav className="relative z-10 flex items-center justify-between px-8 py-5 border-b border-white/5">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-saraswati-500 to-neon-purple flex items-center justify-center">
            <span className="text-white font-bold text-lg">S</span>
          </div>
          <span className="text-xl font-bold gradient-text">Saraswati</span>
        </div>
        <div className="flex items-center gap-4">
          <Link href="/create" className="btn-outline text-sm">
            Start Broadcasting
          </Link>
          <Link href="/join" className="btn-primary text-sm">
            Join Room
          </Link>
        </div>
      </nav>

      {/* Hero */}
      <main className="relative z-10 flex flex-col items-center justify-center px-8 pt-20 pb-32">
        <div className="animate-slide-up text-center max-w-4xl">
          {/* Live waveform visualization */}
          <div className="flex items-end justify-center gap-1 mb-8 h-10">
            {Array.from({ length: 8 }).map((_, i) => (
              <div
                key={i}
                className="waveform-bar"
                style={{
                  animationDelay: `${i * 0.12}s`,
                  height: `${12 + Math.random() * 24}px`,
                }}
              />
            ))}
          </div>

          <h1 className="text-5xl md:text-7xl font-extrabold leading-tight mb-6">
            <span className="gradient-text">Real-Time</span>
            <br />
            <span className="text-white">Multilingual Speech</span>
            <br />
            <span className="gradient-text">Translation</span>
          </h1>

          <p className="text-lg md:text-xl text-[var(--text-secondary)] max-w-2xl mx-auto mb-12 leading-relaxed">
            Live streaming platform with phrase-by-phrase translation.
            Speaker voice identity preservation. 2–5 second target latency.
            No uploads — continuous real-time processing.
          </p>

          {/* Language pills */}
          <div className="flex flex-wrap items-center justify-center gap-3 mb-12">
            {LANGUAGES.map((lang) => (
              <span key={lang} className="lang-pill">
                {lang}
              </span>
            ))}
          </div>

          {/* CTA buttons */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-4 mb-16">
            <Link href="/create" className="btn-primary text-lg px-10 py-4">
              🎙️ Start Broadcasting
            </Link>
            <Link href="/join" className="btn-outline text-lg px-10 py-4">
              🎧 Join as Audience
            </Link>
          </div>
        </div>

        {/* Feature cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 max-w-5xl w-full mt-8 animate-fade-in">
          <FeatureCard
            icon="🔊"
            title="Live Voice Preservation"
            description="Speaker-conditioned TTS preserves the presenter's vocal identity across all target languages."
            glowClass="glow-cyan"
          />
          <FeatureCard
            icon="⚡"
            title="Ultra-Low Latency"
            description="2–5 second end-to-end delay with real-time metrics for every pipeline stage."
            glowClass="glow-purple"
          />
          <FeatureCard
            icon="🔒"
            title="Privacy First"
            description="Explicit consent gating, encrypted transport, automatic data deletion, and full audit logs."
            glowClass="glow-green"
          />
        </div>

        {/* Architecture preview */}
        <div className="glass-card p-8 mt-16 max-w-4xl w-full">
          <h2 className="text-xl font-bold mb-6 text-center">
            <span className="gradient-text">Pipeline Architecture</span>
          </h2>
          <div className="flex flex-wrap items-center justify-center gap-3 text-sm font-mono">
            {[
              { label: 'Microphone', color: 'bg-neon-cyan/20 text-neon-cyan' },
              { label: 'WebRTC', color: 'bg-saraswati-500/20 text-saraswati-300' },
              { label: 'VAD', color: 'bg-neon-green/20 text-neon-green' },
              { label: 'ASR', color: 'bg-neon-purple/20 text-neon-purple' },
              { label: 'NMT', color: 'bg-neon-orange/20 text-neon-orange' },
              { label: 'TTS', color: 'bg-neon-pink/20 text-neon-pink' },
              { label: 'Playback', color: 'bg-neon-yellow/20 text-neon-yellow' },
            ].map((step, i) => (
              <div key={step.label} className="flex items-center gap-2">
                <span className={`px-3 py-1.5 rounded-lg ${step.color} font-semibold`}>
                  {step.label}
                </span>
                {i < 6 && <span className="text-[var(--text-muted)]">→</span>}
              </div>
            ))}
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="relative z-10 border-t border-white/5 py-8 text-center text-[var(--text-muted)] text-sm">
        Project Saraswati — National-Level Major Project · Real-Time Multilingual Speech Translation
      </footer>
    </div>
  )
}

function FeatureCard({
  icon,
  title,
  description,
  glowClass,
}: {
  icon: string
  title: string
  description: string
  glowClass: string
}) {
  return (
    <div className={`glass-card p-6 hover:scale-[1.02] transition-transform duration-300 cursor-default`}>
      <div className={`w-12 h-12 rounded-xl flex items-center justify-center text-2xl mb-4 ${glowClass} bg-surface-700`}>
        {icon}
      </div>
      <h3 className="text-lg font-semibold mb-2">{title}</h3>
      <p className="text-[var(--text-secondary)] text-sm leading-relaxed">{description}</p>
    </div>
  )
}
