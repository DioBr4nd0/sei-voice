import numpy as np
import config

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from kokoro import KPipeline
    KOKORO_AVAILABLE = True
except ImportError:
    KOKORO_AVAILABLE = False


class TTSEngine:
    """Kokoro-82M text-to-speech engine with GPU support."""

    def __init__(self, use_cuda: bool = True):
        if not KOKORO_AVAILABLE:
            raise RuntimeError(
                "kokoro not found. Install:\n"
                "  pip install kokoro>=0.9.4 soundfile misaki[en]\n"
                "  sudo apt-get install espeak-ng"
            )

        if use_cuda and TORCH_AVAILABLE and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
            if use_cuda:
                print("[⚠ CUDA not available, falling back to CPU]")

        self.pipeline = KPipeline(lang_code='a', device=self.device)
        self.sample_rate = config.TTS_SAMPLE_RATE
        self.voice = config.KOKORO_VOICE
        self.speed = config.KOKORO_SPEED

        if self.device == "cuda":
            self._verify_gpu()

        print(f"[✓ Kokoro TTS loaded — {self.device.upper()} | "
              f"{self.sample_rate} Hz | voice: {self.voice} | speed: {self.speed}x]")

    def _verify_gpu(self):
        """Confirm model tensors are on CUDA."""
        if not TORCH_AVAILABLE:
            return
        model = getattr(self.pipeline, 'model', None)
        if model is not None and hasattr(model, 'parameters'):
            for p in model.parameters():
                if p.device.type == 'cuda':
                    vram_mb = torch.cuda.memory_allocated() / 1024 / 1024
                    print(f"[✓ GPU verified — VRAM: {vram_mb:.0f} MB]")
                    return
        print("[⚠ Could not verify GPU placement]")

    def synthesize(self, text: str) -> bytes:
        """Text → raw int16 PCM bytes."""
        text = text.strip().replace("\n", " ").replace("\r", " ")
        if not text:
            return b""

        try:
            chunks = []
            for _, _, audio_np in self.pipeline(text, voice=self.voice, speed=self.speed):
                if audio_np is not None and len(audio_np) > 0:
                    chunks.append(audio_np)

            if not chunks:
                return b""

            full_audio = np.concatenate(chunks)
            return (full_audio * 32767).astype(np.int16).tobytes()

        except Exception as e:
            print(f"[TTS Error: {e}]")
            return b""

    def drain(self):
        pass

    def close(self):
        try:
            del self.pipeline
            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("[✓ TTS closed]")