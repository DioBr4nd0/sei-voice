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
WHISPER_MODEL    = "base"       # ← back to "base" for accuracy
WHISPER_LANGUAGE = "en"         # ← force English
BEAM_SIZE        = 1
BEST_OF          = 1
TEMPERATURE_STT  = 0.0

# LLM
LLM_REPO_ID      = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
LLM_FILENAME     = "qwen2.5-0.5b-instruct-q8_0.gguf"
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