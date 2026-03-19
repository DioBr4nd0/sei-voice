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
        """Clean up mic audio before transcription."""
        audio = audio.astype(np.float32)

        # 1. Remove DC offset
        audio = audio - np.mean(audio)

        # 2. Check if there's any signal
        peak = np.max(np.abs(audio))
        if peak < 0.005:
            return audio  # essentially silence, don't amplify noise

        # 3. Normalize to use full dynamic range
        audio = audio / peak * 0.95

        # 4. Simple noise gate — reduce (don't zero) very quiet parts
        noise_floor = np.percentile(np.abs(audio), 15)
        gate = noise_floor * 3
        quiet_mask = np.abs(audio) < gate
        audio[quiet_mask] *= 0.1

        # 5. Pad with 80ms silence on each side (prevents word clipping at boundaries)
        pad = int(0.08 * config.SAMPLE_RATE)
        audio = np.pad(audio, (pad, pad), mode="constant")

        return audio

    def transcribe(self, audio: np.ndarray) -> str:
        audio_duration = len(audio) / config.SAMPLE_RATE

        # Skip very short audio (< 0.3s is almost certainly not real speech)
        if audio_duration < 0.3:
            if config.DEBUG:
                print(f"  [STT] skipping too-short audio ({audio_duration:.2f}s)")
            return ""

        # Preprocess
        audio = self.preprocess(audio)

        t0 = time.time()
        try:
            segments, info = self.model.transcribe(
                audio,
                language=config.WHISPER_LANGUAGE,
                beam_size=config.BEAM_SIZE,
                best_of=config.BEST_OF,
                temperature=config.TEMPERATURE_STT,
                condition_on_previous_text=False,  # prevents hallucination buildup
                vad_filter=False,                  # we already have external Silero VAD
                no_speech_threshold=0.6,
                without_timestamps=True,           # skip timestamp math → faster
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