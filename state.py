import queue
import threading

# ─── Shared State ───
interrupt_flag = False
agent_speaking = False
shutdown_flag  = False
recorder       = None

tts_queue   = queue.Queue()
audio_queue = queue.Queue()

# ─── Locks ───
_interrupt_lock = threading.Lock()
_speaking_lock  = threading.Lock()
_shutdown_lock  = threading.Lock()
_recorder_lock  = threading.Lock()


def set_interrupt(flag: bool):
    global interrupt_flag
    with _interrupt_lock:
        interrupt_flag = flag

def get_interrupt() -> bool:
    with _interrupt_lock:
        return interrupt_flag

def set_agent_speaking(flag: bool):
    global agent_speaking
    with _speaking_lock:
        agent_speaking = flag

def get_agent_speaking() -> bool:
    with _speaking_lock:
        return agent_speaking

def set_shutdown(flag: bool):
    global shutdown_flag
    with _shutdown_lock:
        shutdown_flag = flag

def get_shutdown() -> bool:
    with _shutdown_lock:
        return shutdown_flag

def set_recorder(rec):
    global recorder
    with _recorder_lock:
        recorder = rec

def get_recorder():
    with _recorder_lock:
        return recorder

def reset_state():
    """Clean up after interruption."""
    set_interrupt(False)
    set_agent_speaking(False)
    while not tts_queue.empty():
        try:
            tts_queue.get_nowait()
        except queue.Empty:
            break
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break