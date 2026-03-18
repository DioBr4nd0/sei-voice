import os
import torch

# --- Audio & VAD Settings ---
SAMPLE_RATE = 16000
CHUNK_SIZE = 512
SILENCE_LIMIT = 15      # ~480ms of silence triggers processing
VAD_THRESHOLD = 0.65    # Higher = ignores ambient noise better
PIPER_SAMPLE_RATE = 22050

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_PATH = os.path.join(BASE_DIR, "knowledge_base.txt")
PIPER_VOICE_MODEL = os.path.join(BASE_DIR, "en_US-lessac-medium.onnx")