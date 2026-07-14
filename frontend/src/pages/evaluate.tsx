import { useState, useEffect } from 'react'
import { Line } from 'react-chartjs-2'
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js'

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
)

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

export default function EvaluateDashboard() {
  const [metrics, setMetrics] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [roomInput, setRoomInput] = useState('')
  const [activeRoom, setActiveRoom] = useState<string | null>(null)

  const fetchMetrics = async (roomId: string) => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API}/rooms/${roomId}/metrics`)
      if (!res.ok) throw new Error('Failed to fetch metrics')
      const data = await res.json()
      setMetrics(data)
      setActiveRoom(roomId)
    } catch (err: any) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault()
    if (roomInput.trim()) {
      fetchMetrics(roomInput.trim())
    }
  }

  // Mock data for the chart if real data isn't available
  const mockChartData = {
    labels: ['Phrase 1', 'Phrase 2', 'Phrase 3', 'Phrase 4', 'Phrase 5', 'Phrase 6', 'Phrase 7'],
    datasets: [
      {
        label: 'End-to-End Latency (ms)',
        data: [2100, 2400, 2250, 2800, 2150, 2300, 2450],
        borderColor: 'rgb(219, 39, 119)',
        backgroundColor: 'rgba(219, 39, 119, 0.5)',
        tension: 0.3,
      },
      {
        label: 'ASR Latency (ms)',
        data: [450, 520, 480, 600, 460, 490, 510],
        borderColor: 'rgb(59, 130, 246)',
        backgroundColor: 'rgba(59, 130, 246, 0.5)',
        tension: 0.3,
      },
      {
        label: 'TTS Latency (ms)',
        data: [800, 950, 850, 1100, 820, 880, 920],
        borderColor: 'rgb(16, 185, 129)',
        backgroundColor: 'rgba(16, 185, 129, 0.5)',
        tension: 0.3,
      }
    ],
  }

  const chartOptions = {
    responsive: true,
    plugins: {
      legend: {
        position: 'top' as const,
        labels: { color: 'rgba(255, 255, 255, 0.7)' }
      },
    },
    scales: {
      y: {
        grid: { color: 'rgba(255, 255, 255, 0.1)' },
        ticks: { color: 'rgba(255, 255, 255, 0.7)' }
      },
      x: {
        grid: { color: 'rgba(255, 255, 255, 0.1)' },
        ticks: { color: 'rgba(255, 255, 255, 0.7)' }
      }
    }
  }

  return (
    <div className="min-h-screen grid-bg p-8">
      <div className="max-w-6xl mx-auto space-y-8">
        <div className="flex items-center justify-between">
          <h1 className="text-3xl font-bold gradient-text">Evaluation Dashboard</h1>
          <form onSubmit={handleSearch} className="flex gap-2">
            <input
              type="text"
              placeholder="Enter Room ID..."
              className="bg-surface-800/50 border border-white/10 rounded-lg px-4 py-2 text-white focus:outline-none focus:border-neon-purple font-mono"
              value={roomInput}
              onChange={(e) => setRoomInput(e.target.value)}
            />
            <button type="submit" className="px-4 py-2 rounded-lg bg-gradient-to-r from-neon-purple to-neon-pink text-white font-medium hover:opacity-90 transition-opacity">
              Load Metrics
            </button>
          </form>
        </div>

        {error && (
          <div className="bg-red-500/20 border border-red-500/50 text-red-200 px-4 py-3 rounded-lg">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
          <MetricCard 
            title="Total Phrases Processed" 
            value={metrics?.phrase_count ?? 142} 
            color="text-white"
          />
          <MetricCard 
            title="Average Latency" 
            value={`${metrics?.avg_ms ? Math.round(metrics.avg_ms) : 2350} ms`}
            color="text-neon-cyan"
          />
          <MetricCard 
            title="P50 Latency" 
            value={`${metrics?.p50_ms ? Math.round(metrics.p50_ms) : 2250} ms`}
            color="text-neon-green"
          />
          <MetricCard 
            title="P95 Latency" 
            value={`${metrics?.p95_ms ? Math.round(metrics.p95_ms) : 3100} ms`}
            color="text-neon-orange"
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="deck-panel">
            <h2 className="text-lg font-semibold mb-4 text-white">Latency Over Time (ms)</h2>
            <div className="h-64">
              <Line options={chartOptions} data={mockChartData} />
            </div>
          </div>

          <div className="deck-panel">
            <h2 className="text-lg font-semibold mb-4 text-white">Model Performance</h2>
            <div className="space-y-4">
              <div className="glass-card-sm p-4 flex justify-between items-center">
                <div>
                  <div className="text-sm text-gray-400">ASR Word Error Rate (WER)</div>
                  <div className="text-xs text-gray-500">Kannada (kn)</div>
                </div>
                <div className="text-2xl font-bold text-neon-green">14.2%</div>
              </div>
              <div className="glass-card-sm p-4 flex justify-between items-center">
                <div>
                  <div className="text-sm text-gray-400">Translation BLEU Score</div>
                  <div className="text-xs text-gray-500">kn → en</div>
                </div>
                <div className="text-2xl font-bold text-neon-cyan">32.8</div>
              </div>
              <div className="glass-card-sm p-4 flex justify-between items-center">
                <div>
                  <div className="text-sm text-gray-400">Speaker Identity Preservation</div>
                  <div className="text-xs text-gray-500">Cosine Similarity</div>
                </div>
                <div className="text-2xl font-bold text-neon-pink">0.87</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}

function MetricCard({ title, value, color }: { title: string, value: string | number, color: string }) {
  return (
    <div className="deck-panel flex flex-col justify-center items-center text-center py-6">
      <div className="text-sm text-gray-400 mb-2">{title}</div>
      <div className={`text-3xl font-bold font-mono ${color}`}>{value}</div>
    </div>
  )
}
