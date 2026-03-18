import os
import select
import subprocess
import time

class PersistentPiper:
    def __init__(self, piper_binary, model_path):
        self.piper_binary = piper_binary
        self.model_path = model_path
        self.proc = None
        self._fd = None
        self._start()

    def _start(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = subprocess.Popen(
            [self.piper_binary, "--model", self.model_path, "--output-raw"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._fd = self.proc.stdout.fileno()

    def synthesize(self, text):
        if self.proc.poll() is not None:
            self._start()
        clean = text.strip().replace("\n", " ").replace("\r", " ")
        if not clean:
            return b""
            
        try:
            self.proc.stdin.write((clean + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except BrokenPipeError:
            self._start()
            self.proc.stdin.write((clean + "\n").encode("utf-8"))
            self.proc.stdin.flush()

        chunks = []
        got_data = False
        while True:
            timeout = 0.15 if got_data else 15.0
            ready, _, _ = select.select([self._fd], [], [], timeout)
            if ready:
                data = os.read(self._fd, 65536)
                if not data:
                    break
                chunks.append(data)
                got_data = True
            else:
                if got_data:
                    break
        return b"".join(chunks)

    def drain(self):
        while True:
            ready, _, _ = select.select([self._fd], [], [], 0.1)
            if ready:
                data = os.read(self._fd, 65536)
                if not data: break
            else:
                break

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
