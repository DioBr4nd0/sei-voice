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

    def transcribe(self, audio: np.ndarray) -> str:
        audio_duration = len(audio) / config.SAMPLE_RATE
        t0 = time.time()

        try:
            segments, info = self.model.transcribe(
                audio,
                language=config.WHISPER_LANGUAGE,   # ← Force English
                beam_size=config.BEAM_SIZE,
                best_of=config.BEST_OF,
                temperature=config.TEMPERATURE_STT,
                vad_filter=True,
                no_speech_threshold=0.6,            # ← Skip chunks that are likely not speech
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