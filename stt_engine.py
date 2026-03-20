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

    def preprocess(self, audio: np.ndarray) -> np.ndarray:
        audio = audio.astype(np.float32)
        audio = audio - np.mean(audio)

        peak = np.max(np.abs(audio))
        if peak < 0.005:
            return audio

        audio = audio / peak * 0.95

        noise_floor = np.percentile(np.abs(audio), 15)
        gate = noise_floor * 3
        quiet_mask = np.abs(audio) < gate
        audio[quiet_mask] *= 0.1

        pad = int(0.03 * config.SAMPLE_RATE)
        audio = np.pad(audio, (pad, pad), mode="constant")

        return audio

    def transcribe(self, audio: np.ndarray) -> str:
        audio_duration = len(audio) / config.SAMPLE_RATE

        if audio_duration < 0.3:
            if config.DEBUG:
                print(f"  [STT] skipping too-short audio ({audio_duration:.2f}s)")
            return ""

        t_pre = time.time()
        audio = self.preprocess(audio)
        preprocess_ms = (time.time() - t_pre) * 1000

        t0 = time.time()
        try:
            segments, info = self.model.transcribe(
                audio,
                language=config.WHISPER_LANGUAGE,
                beam_size=config.BEAM_SIZE,
                best_of=config.BEST_OF,
                temperature=config.TEMPERATURE_STT,
                condition_on_previous_text=False,
                vad_filter=False,
                no_speech_threshold=0.6,
                without_timestamps=True,
            )
            text = "".join(s.text for s in segments).strip()
        except Exception as e:
            print(f"[STT Error: {e}]")
            return ""

        elapsed = time.time() - t0
        if config.DEBUG:
            preview = text[:80] + ("..." if len(text) > 80 else "")
            rtf = elapsed / audio_duration if audio_duration > 0 else 0
            print(
                f"  [STT preprocess:{preprocess_ms:.0f}ms | "
                f"inference:{elapsed:.2f}s | "
                f"audio:{audio_duration:.1f}s | "
                f"RTF:{rtf:.2f}x | "
                f"→ '{preview}']"
            )
        return text