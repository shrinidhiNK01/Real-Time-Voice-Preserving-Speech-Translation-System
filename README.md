# Real-Time Multilingual Speech‑to‑Speech Translation (Project Saraswati)

## Overview
This repository implements a **browser‑based live streaming platform** where a single presenter speaks in real time and audience members receive **translated captions and speech** in Kannada, Hindi, English, Tamil, or Telugu.  The system preserves the presenter’s vocal identity using a cached speaker embedding.

The architecture follows the **Milestone plan** described in the original specification, starting with a mock pipeline (Milestone 1) and progressively adding real AI models.

## Repository Structure
```
Project-Saraswati/
├─ backend/          # FastAPI control plane, live audio WebSocket, consent, room APIs
├─ frontend/         # Next.js DJ-style UI, presenter, audience, evaluation & admin dashboards
├─ cpp_gateway/      # C++ real‑time audio gateway & Dockerfiles
├─ src/              # Core ML Python modules (ASR, NMT, TTS, VAD, Speaker)
├─ scripts/          # Training/evaluation/data prep scripts & ONNX exporters
├─ configs/          # Hyperparameter JSON configs
├─ docs/             # Architecture, milestones, design docs
├─ docker-compose.yml
└─ README.md
```

## Quick Start
```bash
# 1. Start core infrastructure (Redis, LiveKit)
docker compose up -d redis livekit

# 2. Start the Backend API & WebSocket Orchestrator
cd backend
pip install -r requirements.txt pytest
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 3. Start the Next.js Frontend
cd frontend
npm install
npm run dev

# 4. Access the platform:
# - Presenter Console: http://localhost:3000/create
# - Audience Interface: http://localhost:3000/join
# - Admin Dashboard: http://localhost:3000/admin
# - Evaluation Metrics: http://localhost:3000/evaluate
```

## Features Implemented
- **DJ-Style Console**: High-performance glassmorphism UI for presenters with VU meters and real-time latency monitoring.
- **Audience Dashboard**: Multi-language channel selection with phrase-by-phrase translated captions.
- **Consent & Security Flow**: Required explicit consent gating before recording speaker embedding reference audio. Audit trails via Redis.
- **Live Pipeline Orchestrator**: Async Python processing of WebRTC/WebSocket audio chunks.
- **Audio Models**: Energy/Silero VAD Endpointing, Conformer ASR, Marian NMT, Speaker Encoder (ECAPA-TDNN), and Multilingual VITS TTS with Neural Vocoder.
- **Data & MLOps Scripts**: Full suite of training, inference, synthetic data generation, and ONNX export scripts.
- **Tests**: Pytest suites validating backend functionality, room lifecycle, and consent flows.

## ML Training & Export
To prepare data and train the mock models, use the scripts directory:
```bash
python scripts/prepare_data.py
python scripts/train_asr.py
python scripts/export_onnx.py --model all
```

*Note: For production, real language datasets (e.g. CIIL) must be provided to the data directory before running full training.*
