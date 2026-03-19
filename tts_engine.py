import os
import select
import subprocess

class PersistentPiper:
    def __init__(self, piper_bin: str, model_path: str):
        self.piper_bin  = piper_bin
        self.model_path = model_path
        self.proc       = None
        self._fd        = None
        self._start()

    def _start(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = subprocess.Popen(
            [self.piper_bin, "--model", self.model_path, "--output-raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._fd = self.proc.stdout.fileno()
        print(f"[✓ Piper started (PID {self.proc.pid})]")

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def synthesize(self, text: str) -> bytes:
        if not self.is_alive():
            print("[⚠ Piper dead, restarting...]")
            self._start()
        clean = text.strip().replace("\n", " ").replace("\r", " ")
        if not clean:
            return b""
        try:
            self.proc.stdin.write((clean + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            print(f"[⚠ Piper pipe error: {e}, restarting...]")
            self._start()
            try:
                self.proc.stdin.write((clean + "\n").encode("utf-8"))
                self.proc.stdin.flush()
            except Exception as e2:
                print(f"[✗ Piper restart failed: {e2}]")
                return b""

        chunks   = []
        got_data = False
        while True:
            timeout = 0.15 if got_data else 15.0
            ready, _, _ = select.select([self._fd], [], [], timeout)
            if ready:
                data = os.read(self._fd, 65536)
                if not data:
                    print("[⚠ Piper EOF]")
                    break
                chunks.append(data)
                got_data = True
            else:
                if got_data:
                    break
                print("[⚠ Piper timeout]")
                break
        return b"".join(chunks)

    def drain(self):
        drained = 0
        while True:
            ready, _, _ = select.select([self._fd], [], [], 0.1)
            if ready:
                data = os.read(self._fd, 65536)
                drained += len(data) if data else 0
                if not data:
                    break
            else:
                break
        if drained:
            print(f"  [piper] drained {drained} bytes")

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            print("[✓ Piper shut down]")