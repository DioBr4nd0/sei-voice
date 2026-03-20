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


class GPUPiperTTS:
    """
    Kokoro-82M TTS on CUDA GPU.
    Name kept for backward compat with main.py imports.
    """

    def __init__(self, model_path: str = None, config_path: str = None, use_cuda: bool = True):
        if not KOKORO_AVAILABLE:
            raise RuntimeError(
                "kokoro not found. Install:\n"
                "  pip install kokoro>=0.9.4 soundfile misaki[en]\n"
                "  sudo apt-get install espeak-ng"
            )

        # ── Determine device ──
        if use_cuda and TORCH_AVAILABLE and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
            if use_cuda:
                print("[⚠ CUDA not available, falling back to CPU]")

        # ── Load pipeline ──
        self.pipeline = KPipeline(lang_code='a', device=self.device)

        self.sample_rate = 24000
        self.voice = getattr(config, 'KOKORO_VOICE', 'af_heart')
        self.speed = getattr(config, 'KOKORO_SPEED', 1.0)

        # ── Verify GPU usage ──
        if self.device == "cuda":
            self._verify_gpu()

        print(f"[✓ Kokoro TTS loaded — {self.device.upper()} | {self.sample_rate} Hz | voice: {self.voice} | speed: {self.speed}x]")

    def _verify_gpu(self):
        """Confirm model tensors are actually on CUDA."""
        if not TORCH_AVAILABLE:
            return

        gpu_confirmed = False
        # Check model parameters
        model = getattr(self.pipeline, 'model', None)
        if model is not None and hasattr(model, 'parameters'):
            for p in model.parameters():
                if p.device.type == 'cuda':
                    gpu_confirmed = True
                    break
                else:
                    print(f"[⚠ Model tensor on {p.device}, NOT cuda!]")
                    break

        if gpu_confirmed:
            vram_mb = torch.cuda.memory_allocated() / 1024 / 1024
            print(f"[✓ GPU verified — model on CUDA | VRAM: {vram_mb:.0f} MB]")
        else:
            print("[⚠ Could not verify GPU placement — model may be on CPU]")

    def synthesize(self, text: str) -> bytes:
        """Text → raw int16 PCM bytes."""
        text = text.strip().replace("\n", " ").replace("\r", " ")
        if not text:
            return b""

        try:
            audio_chunks = []
            for _, _, audio_np in self.pipeline(text, voice=self.voice, speed=self.speed):
                if audio_np is not None and len(audio_np) > 0:
                    audio_chunks.append(audio_np)

            if not audio_chunks:
                return b""

            full_audio = np.concatenate(audio_chunks)
            audio_i16 = (full_audio * 32767).astype(np.int16)
            return audio_i16.tobytes()

        except Exception as e:
            print(f"[TTS Error: {e}]")
            if config.DEBUG:
                import traceback
                traceback.print_exc()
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
        print("[✓ Kokoro TTS closed]")