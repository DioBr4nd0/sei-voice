import queue

class AgentState:
    def __init__(self):
        self.interrupt_flag = False
        self.agent_speaking = False
        self.tts_queue = queue.Queue()
        self.audio_queue = queue.Queue()
        
    def clear_tts_queue(self):
        while not self.tts_queue.empty():
            try:
                self.tts_queue.get_nowait()
            except queue.Empty:
                break

    def drain_audio_queue(self):
        """Prevents processing old mic audio while the AI was thinking."""
        drained = 0
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
                drained += 1
            except queue.Empty:
                break
        return drained