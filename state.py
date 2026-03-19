import queue
import threading

interrupt_flag  = False
agent_speaking  = False
shutdown_flag   = False
tts_queue       = queue.Queue()
audio_queue     = queue.Queue()
recorder        = None          # CallRecorder instance (or None)

interrupt_lock  = threading.Lock()
speaking_lock   = threading.Lock()
shutdown_lock   = threading.Lock()
recorder_lock   = threading.Lock()


def set_interrupt(flag: bool):
    global interrupt_flag
    with interrupt_lock:
        interrupt_flag = flag

def get_interrupt() -> bool:
    with interrupt_lock:
        return interrupt_flag

def set_agent_speaking(flag: bool):
    global agent_speaking
    with speaking_lock:
        agent_speaking = flag

def get_agent_speaking() -> bool:
    with speaking_lock:
        return agent_speaking

def set_shutdown(flag: bool):
    global shutdown_flag
    with shutdown_lock:
        shutdown_flag = flag

def get_shutdown() -> bool:
    with shutdown_lock:
        return shutdown_flag

def set_recorder(rec):
    global recorder
    with recorder_lock:
        recorder = rec

def get_recorder():
    with recorder_lock:
        return recorder

def reset_state():
    """Clean up after interruption."""
    set_interrupt(False)
    set_agent_speaking(False)
    drained = 0
    while not tts_queue.empty():
        try:
            tts_queue.get_nowait()
            drained += 1
        except queue.Empty:
            break
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break
    if drained > 0:
        print(f"  [state] drained {drained} TTS items")