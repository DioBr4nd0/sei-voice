import os

# ─── Audio ───
SAMPLE_RATE    = 16000
CHUNK_SIZE     = 512
SILENCE_LIMIT  = 14
VAD_THRESHOLD  = 0.65
MIC_DEVICE     = None  # None = system default, or device index

# ─── TTS (Kokoro) ───
TTS_SAMPLE_RATE = 24000
TTS_USE_CUDA    = True
KOKORO_VOICE    = "af_heart"
KOKORO_SPEED    = 1.1

# ─── Whisper STT ───
WHISPER_MODEL    = "small.en"
WHISPER_LANGUAGE = "en"
BEAM_SIZE        = 1
BEST_OF          = 1
TEMPERATURE_STT  = 0.0

# ─── LLM ───
LLM_REPO_ID      = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LLM_FILENAME     = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LLM_MAX_TOKENS   = 150
LLM_TEMPERATURE  = 0.1

# ─── Chunking (latency optimization) ───
FIRST_CHUNK_MIN_WORDS   = 3
FIRST_CHUNK_FORCE_WORDS = 8

# ─── Agent ───
AGENT_NAME       = "Wise Voice Agent"
WELCOME_MESSAGE  = (
    "Thank you for calling Wise. "
    "I'm your virtual assistant and I can help you with your "
    "money transfer status and related questions. "
    "How can I help you today?"
)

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

# ─── Guardrails ───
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

WISE_KEYWORDS = [
    "wise", "transfer", "money", "send", "sent", "sending", "payment", "pay", "paid",
    "fee", "fees", "cost", "charge", "track", "tracking", "tracker", "status",
    "delay", "delayed", "slow", "late", "recipient", "receiver", "bank",
    "complete", "completed", "pending", "processing", "cancelled", "cancel",
    "reference", "number", "proof", "statement", "screenshot",
    "verify", "verification", "identity", "id", "document",
    "currency", "exchange", "rate", "convert", "conversion",
    "account", "balance", "limit",
    "refund", "return", "returned",
    "utr", "swift", "iban",
    "how long", "when will", "where is", "where's",
    "arrived", "arrive", "received", "receive",
]

ALLOW_PHRASES = [
    "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
    "thanks", "thank you", "okay", "ok", "bye", "goodbye", "good bye",
    "yes", "no", "sure", "alright", "got it", "understood",
    "that's all", "nothing else", "no more", "no question",
    "your name", "who are you", "what can you do", "what do you do",
    "help me", "can you help", "help",
]

OFF_TOPIC_RESPONSE = (
    "I'm sorry, that question is outside what I can help with. "
    "I can only assist with Wise money transfer questions. "
    "Let me connect you with a human agent who may be able to help."
)

HALLUCINATION_PHRASES = [
    "thank you", "thanks for watching",
    "subscribe", "bye", "you",
]

DEBUG = True