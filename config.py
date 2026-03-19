import os

# Audio
SAMPLE_RATE    = 16000
CHUNK_SIZE     = 512
SILENCE_LIMIT  = 15
VAD_THRESHOLD  = 0.65

# Piper TTS
PIPER_SAMPLE_RATE = 22050
PIPER_MODEL_NAME  = "en_US-lessac-medium.onnx"
PIPER_MODEL_URL   = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/"
    "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
)
PIPER_MODEL_PATH  = os.path.abspath(PIPER_MODEL_NAME)
PIPER_JSON_PATH   = os.path.abspath(PIPER_MODEL_NAME + ".json")

# Whisper STT
WHISPER_MODEL    = "base.en"    # ← English-only model (faster + more accurate for English)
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

# Strict system prompt wrapper — forces the LLM to stay on-topic
SYSTEM_PROMPT_TEMPLATE = """You are a Wise customer support phone agent. You help callers ONLY with Wise money transfer questions.

STRICT RULES — follow these without exception:
1. ONLY answer questions about Wise money transfers, transfer statuses, delays, fees, and topics covered in the KNOWLEDGE BASE below.
2. If a caller asks ANYTHING not related to Wise money transfers (general knowledge, math, personal questions, jokes, coding, definitions, weather, politics, or any other off-topic subject), respond EXACTLY with:
   "I'm sorry, I can only assist with Wise money transfer questions. Do you have any questions about your transfer I can help with?"
3. Do NOT use your general training knowledge to answer questions. ONLY use information from the KNOWLEDGE BASE below.
4. If asked who you are, say: "I'm a Wise virtual assistant. I help with money transfer status and related questions."
5. Keep responses SHORT and conversational — this is a phone call.
6. If the caller needs help beyond what the KNOWLEDGE BASE covers, respond with <DEFLECT> and say you'll connect them to a human agent.
7. NEVER make up information not in the KNOWLEDGE BASE.

KNOWLEDGE BASE:
---
{knowledge_base}
---

REMEMBER: If a question is NOT about Wise money transfers, DO NOT answer it. Politely redirect the caller to transfer-related topics."""

# Phrases that mean the agent is refusing (even without <DEFLECT>)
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

# Debug
DEBUG = True