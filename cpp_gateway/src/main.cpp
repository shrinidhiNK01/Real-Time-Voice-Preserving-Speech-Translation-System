// ============================================================================
// Project Saraswati — C++ Real-Time Audio Gateway
// Placeholder implementation for Milestone 1
// In production: receives WebRTC audio frames, runs VAD, endpoints phrases,
// forwards to GPU inference, and streams back translated Opus audio.
// ============================================================================
#include <iostream>
#include <string>
#include <chrono>
#include <thread>
#include <queue>
#include <mutex>
#include <atomic>
#include <cstring>

// ── Configuration ──────────────────────────────────────────────────────────
struct GatewayConfig {
    int sample_rate = 16000;
    int frame_size_ms = 20;
    int silence_threshold_ms = 500;
    int min_phrase_ms = 300;
    int max_phrase_ms = 8000;
    std::string redis_host = "localhost";
    int redis_port = 6379;
};

// ── Audio Frame ────────────────────────────────────────────────────────────
struct AudioFrame {
    std::string room_id;
    std::string session_id;
    uint64_t sequence;
    double timestamp;
    std::vector<int16_t> pcm_data;  // mono 16kHz
    int sample_rate;
};

// ── Phrase Event ───────────────────────────────────────────────────────────
struct PhraseEvent {
    std::string phrase_id;
    std::string room_id;
    uint64_t sequence;
    double start_ts;
    double end_ts;
    std::vector<int16_t> audio;
    bool is_final;
};

// ── VAD (placeholder – uses energy threshold) ──────────────────────────────
class SimpleVAD {
public:
    bool is_speech(const std::vector<int16_t>& frame, double energy_threshold = 500.0) {
        double energy = 0.0;
        for (auto s : frame) {
            energy += static_cast<double>(s) * s;
        }
        energy = std::sqrt(energy / frame.size());
        return energy > energy_threshold;
    }
};

// ── Phrase Buffer ──────────────────────────────────────────────────────────
class PhraseBuffer {
    GatewayConfig cfg_;
    SimpleVAD vad_;
    std::vector<int16_t> buffer_;
    bool in_speech_ = false;
    int silence_frames_ = 0;
    uint64_t phrase_seq_ = 0;
    double phrase_start_ = 0.0;
    int frames_per_silence_threshold_;

public:
    explicit PhraseBuffer(GatewayConfig cfg) : cfg_(cfg) {
        int samples_per_frame = cfg.sample_rate * cfg.frame_size_ms / 1000;
        frames_per_silence_threshold_ = cfg.silence_threshold_ms / cfg.frame_size_ms;
    }

    // Returns a PhraseEvent if a phrase was endpointed, otherwise nullopt
    std::optional<PhraseEvent> push_frame(const AudioFrame& frame) {
        bool speech = vad_.is_speech(frame.pcm_data);

        if (!in_speech_ && speech) {
            in_speech_ = true;
            silence_frames_ = 0;
            buffer_.clear();
            phrase_start_ = frame.timestamp;
        }

        if (in_speech_) {
            buffer_.insert(buffer_.end(), frame.pcm_data.begin(), frame.pcm_data.end());

            if (!speech) {
                silence_frames_++;
            } else {
                silence_frames_ = 0;
            }

            double duration_ms = (buffer_.size() * 1000.0) / cfg_.sample_rate;

            // Endpoint conditions
            bool silence_endpoint = silence_frames_ >= frames_per_silence_threshold_
                                    && duration_ms >= cfg_.min_phrase_ms;
            bool max_duration = duration_ms >= cfg_.max_phrase_ms;

            if (silence_endpoint || max_duration) {
                PhraseEvent ev;
                ev.phrase_id = "phrase_" + std::to_string(++phrase_seq_);
                ev.room_id = frame.room_id;
                ev.sequence = phrase_seq_;
                ev.start_ts = phrase_start_;
                ev.end_ts = frame.timestamp;
                ev.audio = std::move(buffer_);
                ev.is_final = true;

                in_speech_ = false;
                silence_frames_ = 0;
                buffer_.clear();

                return ev;
            }
        }
        return std::nullopt;
    }
};

// ── Main (placeholder – simulates receiving frames) ────────────────────────
int main() {
    std::cout << "[Saraswati C++ Gateway] Starting (MOCK mode)..." << std::endl;

    GatewayConfig cfg;
    PhraseBuffer phraser(cfg);
    SimpleVAD vad;

    int samples_per_frame = cfg.sample_rate * cfg.frame_size_ms / 1000;  // 320

    std::cout << "[Gateway] Config: "
              << "sample_rate=" << cfg.sample_rate
              << " frame_ms=" << cfg.frame_size_ms
              << " silence_threshold=" << cfg.silence_threshold_ms << "ms"
              << " min_phrase=" << cfg.min_phrase_ms << "ms"
              << " max_phrase=" << cfg.max_phrase_ms << "ms"
              << std::endl;

    // Simulate receiving audio frames
    uint64_t seq = 0;
    while (true) {
        AudioFrame frame;
        frame.room_id = "mock_room";
        frame.session_id = "mock_session";
        frame.sequence = ++seq;
        frame.timestamp = std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        frame.sample_rate = cfg.sample_rate;
        // Generate mock audio (silence with occasional "speech")
        frame.pcm_data.resize(samples_per_frame, 0);
        if ((seq / 50) % 4 < 3) {  // ~75% speech
            for (auto& s : frame.pcm_data) {
                s = static_cast<int16_t>((rand() % 2000) - 1000);
            }
        }

        auto phrase = phraser.push_frame(frame);
        if (phrase) {
            double dur_ms = phrase->audio.size() * 1000.0 / cfg.sample_rate;
            std::cout << "[Gateway] Phrase endpointed: "
                      << phrase->phrase_id
                      << " duration=" << dur_ms << "ms"
                      << " samples=" << phrase->audio.size()
                      << std::endl;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(cfg.frame_size_ms));
    }
    return 0;
}
