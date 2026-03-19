import numpy as np
import wave
import time
import threading


class CallRecorder:
    """
    Records both sides of a call into a single WAV file.
    
    Uses a timeline buffer — mic audio and TTS audio are mixed
    at their real-time positions, producing a natural recording.
    """

    def __init__(self, filename="demo_recording.wav", sample_rate=16000, max_minutes=15):
        self.sr = sample_rate
        self.filename = filename
        self.max_samples = sample_rate * 60 * max_minutes
        self.buffer = np.zeros(self.max_samples, dtype=np.float32)
        self.end_pos = 0
        self.start_time = time.time()
        self.lock = threading.Lock()
        self.active = True
        print(f"[✓ Recording to: {filename} (max {max_minutes} min)]")

    def _current_pos(self):
        return int((time.time() - self.start_time) * self.sr)

    def write(self, audio_f32, source_sr=None):
        """Write audio at current timeline position. Resamples if source_sr differs."""
        if not self.active:
            return

        audio_f32 = audio_f32.flatten().astype(np.float32)

        # Resample if needed (e.g. TTS at 22050 → recording at 16000)
        if source_sr and source_sr != self.sr:
            target_len = int(len(audio_f32) * self.sr / source_sr)
            if target_len < 1:
                return
            x_old = np.linspace(0, 1, len(audio_f32))
            x_new = np.linspace(0, 1, target_len)
            audio_f32 = np.interp(x_new, x_old, audio_f32).astype(np.float32)

        pos = self._current_pos()
        end = min(pos + len(audio_f32), self.max_samples)
        length = end - pos
        if length <= 0:
            return

        with self.lock:
            # Additive mix — handles overlapping barge-in correctly
            self.buffer[pos:end] += audio_f32[:length]
            self.end_pos = max(self.end_pos, end)

    def save(self):
        """Normalize and save to WAV."""
        self.active = False
        with self.lock:
            audio = self.buffer[: self.end_pos].copy()

        if len(audio) == 0:
            print("[⚠ No audio recorded]")
            return

        # Normalize to prevent clipping
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak * 0.9

        audio_i16 = (audio * 32767).astype(np.int16)

        wf = wave.open(self.filename, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(self.sr)
        wf.writeframes(audio_i16.tobytes())
        wf.close()

        duration = self.end_pos / self.sr
        print(f"[✓ Recording saved: {self.filename} ({duration:.1f}s)]")