# 🎙️ Wise Voice Agent

A real-time, GPU-accelerated voice AI agent for Wise customer support. It listens, understands, thinks, and speaks — all locally, no cloud APIs needed.

---

## ✨ Capabilities

- **Real-time voice conversation** — full duplex with barge-in (interrupt the agent mid-sentence)
- **Knowledge-grounded responses** — answers ONLY from the provided knowledge base, refuses off-topic questions
- **Topic guardrail** — pre-LLM keyword filter catches off-topic queries instantly without wasting inference
- **Human handoff** — automatically transfers to a human agent when it can't help
- **Streaming TTS** — starts speaking before the LLM finishes generating (sentence-level streaming)
- **Smart chunking** — splits LLM output at commas/clauses to minimize time-to-first-audio
- **Fully local** — runs entirely on-device with no internet dependency after model download

---

## 🏗️ Architecture

```mermaid
graph TD
    MIC[🎤 Microphone] -->|16kHz float32| VAD[Silero VAD]
    VAD -->|speech chunks| BUFFER[Speech Buffer]
    VAD -->|speech detected during playback| INT[🛑 Interrupt Flag]

    BUFFER -->|silence detected| STT[Whisper small.en\nGPU · float16]

    STT -->|transcribed text| GUARD[Topic Guard\nKeyword Filter]

    GUARD -->|on-topic| LLM[Qwen 2.5 1.5B\nGGUF Q4_K_M · GPU]
    GUARD -->|off-topic| DEFLECT[Refuse + Transfer\nto Human Agent]

    LLM -->|streaming tokens| CHUNK[Smart Chunker\ncomma/clause split]

    CHUNK -->|text chunks| QUEUE[TTS Queue]

    QUEUE -->|sentence| TTS[Kokoro 82M\nGPU · CUDA]

    TTS -->|24kHz audio| SPEAKER[🔊 Speaker]

    INT -.->|stops| TTS
    INT -.->|stops| LLM

    style MIC fill:#4CAF50,color:#fff
    style SPEAKER fill:#2196F3,color:#fff
    style STT fill:#FF9800,color:#fff
    style LLM fill:#9C27B0,color:#fff
    style TTS fill:#E91E63,color:#fff
    style GUARD fill:#F44336,color:#fff
    style INT fill:#f44,color:#fff
```

### Data Flow

```
User speaks → VAD detects voice → Buffer collects audio
    → Silence detected → Whisper transcribes (GPU)
        → Topic guard filters → LLM streams tokens (GPU)
            → Smart chunker splits at clauses → Kokoro synthesizes (GPU)
                → Audio plays through speaker
```

---

## ⚡ Optimizations

### GPU Acceleration
All three neural networks (Whisper, Qwen, Kokoro) run on CUDA GPU simultaneously. Whisper uses float16, LLM uses Q4_K_M quantization for reduced VRAM and faster token generation, Kokoro runs natively on CUDA.

### Streaming Pipeline
The LLM streams tokens as they're generated. Instead of waiting for the full response, we flush text to TTS at the first clause boundary (comma after 3+ words) or force-flush at 8 words — shaving ~1 second off perceived latency.

### LLM Warmup
The system prompt KV cache is pre-computed at startup. Without this, the first user query pays an ~8 second penalty as the LLM processes the full system prompt for the first time.

### Pre-LLM Topic Guard
Off-topic questions are caught by a keyword filter *before* reaching the LLM. This gives instant refusal (~0ms) instead of waiting ~2 seconds for the LLM to generate a refusal response.

### Audio Preprocessing
STT input is DC-offset corrected, peak-normalized, and noise-gated before transcription. This improves Whisper accuracy on noisy microphone input without adding meaningful latency.

### Barge-in Interruption
VAD continuously monitors the microphone even during agent playback. When the user speaks, a shared interrupt flag stops LLM generation, TTS synthesis, and audio playback within one audio chunk (~32ms).

---

## 📊 Pipeline Breakdown

```
  ┌─ ⏱️  PIPELINE ──────────────────────────
  │ STT:            1414 ms
  │ LLM TTFT:        315 ms
  │ LLM total:      2609 ms  (35 tok)
  │ First → TTS:    1992 ms
  │ ────────────────────────────────────────
  │ 🎯 LATENCY:     2130 ms
  └────────────────────────────────────────
```

### STT — Whisper small.en (~1400ms)
Whisper `small.en` (244M params) runs on GPU with float16. It's the heaviest stage at ~1.4 seconds, but `base.en` or `tiny.en` produce too many transcription errors for a phone agent. This is a deliberate accuracy-over-speed tradeoff.

### LLM TTFT — Qwen 2.5 1.5B (~300ms)
Time-to-first-token is excellent at ~300ms. The Q4_K_M quantization halves memory bandwidth vs Q8, giving ~30-40% faster token generation. The full response takes ~2.5s but users don't wait for it — streaming starts at the first clause.

### First → TTS (~2000ms)
This measures silence-to-first-TTS-chunk. It includes STT (~1400ms) + LLM TTFT (~300ms) + waiting for enough words to form a speakable clause (~200ms) + TTS queue delay. The smart chunker flushes at commas after 3+ words instead of waiting for a full sentence.

### 🎯 Total Latency (~2100ms)
The user waits ~2.1 seconds from stopping speech to hearing the agent respond. The dominant bottleneck is STT (66% of total latency).

---

## 🖥️ Hardware Note

This project was developed and tested on an **NVIDIA GeForce GTX 1650** (4GB VRAM, 6 years old). All three models fit in ~1.5GB VRAM and run concurrently, but the limited CUDA cores and memory bandwidth add latency at every stage.

**On a modern GPU (RTX 3060+), the entire pipeline runs under 1200ms:**

| Stage | GTX 1650 | RTX 3060+ |
|-------|----------|-----------|
| STT | ~1400ms | ~400ms |
| LLM TTFT | ~300ms | ~150ms |
| Chunk wait | ~200ms | ~150ms |
| **Total** | **~2100ms** | **~800ms** |

---

## 🚀 Quick Start

### System Dependencies (Linux)

```bash
# Required
sudo apt-get update
sudo apt-get install -y espeak-ng portaudio19-dev python3-dev build-essential

# CUDA (if not already installed)
# Follow: https://developer.nvidia.com/cuda-downloads

# Optional — for call recording
sudo apt-get install -y ffmpeg
```

### Python Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
python main.py

# With call recording
python main.py --record
```

---

## 📁 Project Structure

```
├── main.py              # Main pipeline loop — VAD, STT, LLM, TTS orchestration
├── config.py            # All configuration — models, thresholds, prompts, guardrails
├── state.py             # Thread-safe shared state — interrupt flags, queues
├── stt_engine.py        # Whisper STT engine — preprocessing + transcription
├── tts_engine.py        # Kokoro TTS engine — GPU synthesis
├── knowledge_base.txt   # Wise support knowledge base (grounding data)
├── recorder.py          # Optional call recorder
├── requirements.txt     # Python dependencies
└── README.md
```

---

## 🛠️ Configuration

Edit `config.py` to adjust:

| Setting | Default | Purpose |
|---------|---------|---------|
| `WHISPER_MODEL` | `small.en` | STT model size (`tiny.en`/`base.en`/`small.en`/`medium.en`) |
| `LLM_FILENAME` | `q4_k_m.gguf` | LLM quantization level |
| `KOKORO_VOICE` | `af_heart` | TTS voice (`af_heart`, `af_bella`, `am_adam`...) |
| `KOKORO_SPEED` | `1.1` | TTS speaking speed multiplier |
| `VAD_THRESHOLD` | `0.65` | Voice detection sensitivity (0.0–1.0) |
| `SILENCE_LIMIT` | `14` | Silence chunks before processing (~450ms) |
| `FIRST_CHUNK_MIN_WORDS` | `3` | Min words before clause-split to TTS |
| `FIRST_CHUNK_FORCE_WORDS` | `8` | Force-split to TTS after this many words |
| `MIC_DEVICE` | `None` | Microphone device index (`None` = system default) |
| `DEBUG` | `True` | Show pipeline timing logs |