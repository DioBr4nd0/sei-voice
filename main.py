import time
import shutil
import threading
import sys
import numpy as np
import sounddevice as sd
import torch
import warnings
from faster_whisper import WhisperModel
from llama_cpp import Llama
from huggingface_hub import hf_hub_download

import config
from state import AgentState
from tts_engine import PersistentPiper

warnings.filterwarnings("ignore")

# --- 1. Initialize State & Prompt ---
state = AgentState()

def get_system_prompt():
    with open(config.KB_PATH, "r") as f:
        kb_text = f.read()
    return f"""You are a Wise customer support voice agent. Be brief, conversational, and helpful. Answer using ONLY this FAQ:
{kb_text}
CRITICAL: If asked anything else, reply ONLY with: "I cannot help with that, let me transfer you to a human. <DEFLECT>" """

chat_history = [{"role": "system", "content": get_system_prompt()}]

# --- 2. Load Models ---
print("Loading Models (STT, VAD, LLM)...")
stt_model = WhisperModel("tiny", device=config.DEVICE, compute_type=config.COMPUTE_TYPE)
vad_model, _ = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True)

llm_path = hf_hub_download(repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF", filename="qwen2.5-0.5b-instruct-q8_0.gguf")
llm = Llama(model_path=llm_path, n_gpu_layers=-1, n_ctx=2048, verbose=False)

piper_bin = shutil.which("piper")
piper_tts = PersistentPiper(piper_bin, config.PIPER_VOICE_MODEL)

# --- 3. Audio Handlers ---
def audio_callback(indata, frames, time_info, status):
    state.audio_queue.put(indata.copy())

def tts_worker():
    out_stream = sd.OutputStream(samplerate=config.PIPER_SAMPLE_RATE, channels=1, dtype="float32")
    out_stream.start()

    while True:
        text = state.tts_queue.get()
        if text == "<SHUTDOWN>":
            piper_tts.close()
            out_stream.stop()
            out_stream.close()
            break
        if state.interrupt_flag: continue

        state.agent_speaking = True
        raw_audio = piper_tts.synthesize(text)
        
        if state.interrupt_flag or len(raw_audio) < 2:
            state.agent_speaking = False
            continue

        audio_f32 = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32) / 32768.0
        chunk_size = 1024
        
        for i in range(0, len(audio_f32), chunk_size):
            if state.interrupt_flag: break
            out_stream.write(audio_f32[i : i + chunk_size].copy().reshape(-1, 1))

        if state.interrupt_flag:
            piper_tts.drain()
            state.clear_tts_queue()
            state.interrupt_flag = False

        state.agent_speaking = False

threading.Thread(target=tts_worker, daemon=True).start()

# --- 4. Main Event Loop ---
def main():
    print("\n[System Ready] Speak now! (Ensure you are wearing headphones)\n")
    speech_buffer = []
    is_speaking = False
    silence_counter = 0

    with sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="float32", blocksize=config.CHUNK_SIZE, callback=audio_callback):
        try:
            while True:
                chunk = state.audio_queue.get()
                audio_tensor = torch.from_numpy(chunk.flatten())
                speech_prob = vad_model(audio_tensor, config.SAMPLE_RATE).item()

                # VAD & Barge-in Logic
                if speech_prob > config.VAD_THRESHOLD:
                    if state.agent_speaking and not state.interrupt_flag:
                        print("\n[🛑 INTERRUPTED!]")
                        state.interrupt_flag = True
                    if not is_speaking:
                        print("\n[🎤 Listening...]")
                    is_speaking = True
                    silence_counter = 0
                    speech_buffer.append(chunk)

                elif is_speaking:
                    silence_counter += 1
                    speech_buffer.append(chunk)

                    # Turn Over Logic
                    if silence_counter > config.SILENCE_LIMIT:
                        is_speaking = False
                        while state.agent_speaking: time.sleep(0.01) # Wait for TTS to halt
                        
                        state.drain_audio_queue()

                        # 1. Transcribe
                        full_audio = np.concatenate(speech_buffer).flatten()
                        speech_buffer = []
                        segments, _ = stt_model.transcribe(full_audio, beam_size=1, best_of=1, temperature=0.0, vad_filter=True)
                        user_text = "".join(s.text for s in segments).strip()
                        
                        if not user_text: continue
                        print(f"\033[94mUser:\033[0m {user_text}")
                        chat_history.append({"role": "user", "content": user_text})

                        # 2. LLM Inference & Streaming
                        print("\033[92mAgent:\033[0m ", end="", flush=True)
                        stream = llm.create_chat_completion(messages=chat_history, max_tokens=100, stream=True, temperature=0.1)
                        
                        sentence_buffer, full_response = "", ""
                        for tok in stream:
                            if state.interrupt_flag: break
                            delta = tok["choices"][0]["delta"]
                            if "content" in delta:
                                text = delta["content"]
                                print(text, end="", flush=True)
                                sentence_buffer += text
                                full_response += text

                                if any(p in text for p in [".", "?", "!", "\n"]):
                                    clean = sentence_buffer.replace("<DEFLECT>", "").strip()
                                    if clean: state.tts_queue.put(clean)
                                    sentence_buffer = ""

                        if sentence_buffer.strip() and not state.interrupt_flag:
                            clean = sentence_buffer.replace("<DEFLECT>", "").strip()
                            if clean: state.tts_queue.put(clean)

                        print()
                        chat_history.append({"role": "assistant", "content": full_response})

                        # 3. Deflection Handling
                        if "<DEFLECT>" in full_response:
                            print("\n[📞 Transferring to Human...]")
                            while state.agent_speaking: time.sleep(0.01)
                            state.tts_queue.put("<SHUTDOWN>")
                            sys.exit(0)

        except KeyboardInterrupt:
            print("\nShutting down...")
            state.tts_queue.put("<SHUTDOWN>")

if __name__ == "__main__":
    main()
