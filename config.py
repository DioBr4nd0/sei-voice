import os

# Audio
SAMPLE_RATE    = 16000
CHUNK_SIZE     = 512
SILENCE_LIMIT  = 18          # ← slightly more patience before cutting off
VAD_THRESHOLD  = 0.65

# Microphone — set to None for system default, or device index from test_mic.py
MIC_DEVICE     = None         # ← e.g. set to 6 if your headset mic is device [6]

# Piper TTS
PIPER_SAMPLE_RATE = 22050
PIPER_MODEL_NAME  = "en_US-lessac-medium.onnx"
PIPER_MODEL_URL   = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
)
PIPER_MODEL_PATH  = os.path.abspath(PIPER_MODEL_NAME)
PIPER_JSON_PATH   = os.path.abspath(PIPER_MODEL_NAME + ".json")

# Whisper STT — "small.en" is 3x more accurate than "base.en", still fast on CUDA
WHISPER_MODEL    = "small.en"
WHISPER_LANGUAGE = "en"
BEAM_SIZE        = 1
BEST_OF          = 1
TEMPERATURE_STT  = 0.0

# LLM
LLM_REPO_ID      = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LLM_FILENAME     = "qwen2.5-1.5b-instruct-q8_0.gguf"
LLM_MAX_TOKENS   = 150
LLM_TEMPERATURE  = 0.1

# Agent
AGENT_NAME       = "Wise Voice Agent"
WELCOME_MESSAGE  = (
    "Thank you for calling Wise. "
    "I'm your virtual assistant and I can help you with your "
    "money transfer status and related questions. "
    "How can I help you today?"
)

# Strict system prompt — wraps knowledge base
SYSTEM_PROMPT_TEMPLATE = """You are a Wise customer support phone agent. You help callers ONLY with Wise money transfer questions.

STRICT RULES — follow these without exception:
1. ONLY answer questions about Wise money transfers, transfer statuses, delays, fees, and topics covered in the KNOWLEDGE BASE below.
2. If a caller asks ANYTHING not related to Wise money transfers (general knowledge, math, personal questions, jokes, coding, definitions, weather, science, or ANY off-topic subject), respond EXACTLY with:
   "I'm sorry, I can only help with Wise money transfer questions. Is there anything about your transfer I can assist with?"
3. Do NOT use your general training knowledge. ONLY use the KNOWLEDGE BASE below.
4. If asked who you are or what you can do, say: "I'm a Wise virtual assistant. I help with money transfer status, delays, fees, and related questions."
5. Keep responses SHORT and conversational — this is a phone call, not an essay.
6. If the caller needs help beyond what the KNOWLEDGE BASE covers, say <DEFLECT> and offer to connect them to a human agent.
7. NEVER make up information not in the KNOWLEDGE BASE.

KNOWLEDGE BASE:
---
{knowledge_base}
---

REMEMBER: You are a phone agent for Wise money transfers ONLY. Refuse ALL off-topic questions politely."""

# Refusal phrases for deflection detection
REFUSAL_PHRASES = [
    "i can't assist with that",
    "i cannot assist with that",
    "i can't help with that",
    "i cannot help with that",
    "i'm not able to help",
    "i am not able to help",
    "outside my scope",
    "beyond my scope",
    "not something i can help",
    "let me transfer you",
    "transfer you to a human",
    "connect you with a human",
    "connect you to a human",
]

# Recording — use --record flag to enable
RECORD_CALLS = False          # overridden by --record CLI flag

# Debug
DEBUG = True