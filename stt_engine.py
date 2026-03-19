import time
import numpy as np
from faster_whisper import WhisperModel
import config


class STTEngine:
    def __init__(self, model_name: str, device: str):
        compute_type = "float16" if device == "cuda" else "int8"
        print(f"[STT] Loading Whisper '{model_name}' on {device} ({compute_type})...")
        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )
        print("[✓ STT loaded]")

    def transcribe(self, audio: np.ndarray) -> str:
        audio_duration = len(audio) / config.SAMPLE_RATE
        t0 = time.time()

        try:
            segments, info = self.model.transcribe(
                audio,
                language=config.WHISPER_LANGUAGE,
                beam_size=config.BEAM_SIZE,
                best_of=config.BEST_OF,
                temperature=config.TEMPERATURE_STT,
                condition_on_previous_text=False,   # ← prevents hallucination buildup
                vad_filter=False,                    # ← we already have external VAD, skip redundant internal VAD
                no_speech_threshold=0.6,
                without_timestamps=True,             # ← skip timestamp computation for speed
            )
            text = "".join(s.text for s in segments).strip()
        except Exception as e:
            print(f"[STT Error: {e}]")
            return ""

        elapsed = time.time() - t0
        if config.DEBUG:
            preview = text[:80] + ("..." if len(text) > 80 else "")
            print(f"  [STT {elapsed:.2f}s for {audio_duration:.1f}s audio → '{preview}']")
        return text