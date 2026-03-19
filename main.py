import os
import sys
import time
import queue
import signal
import threading
import traceback
import re
import numpy as np
import sounddevice as sd
import torch
import warnings
import urllib.request
import shutil
from llama_cpp import Llama
from huggingface_hub import hf_hub_download

import config
from state import (
    tts_queue, audio_queue,
    set_interrupt, get_interrupt,
    set_agent_speaking, get_agent_speaking,
    set_shutdown, get_shutdown,
    set_recorder, get_recorder,
    reset_state,
)
from tts_engine import PersistentPiper
from stt_engine import STTEngine

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def is_refusal(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in config.REFUSAL_PHRASES)


def clean_for_tts(text: str) -> str:
    text = text.replace("<DEFLECT>", "")
    text = re.sub(r'\*{1,3}(.+?)\*{1,3}', r'\1', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'^\s*[-*•]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = text.replace('`', '')
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def download_piper_model():
    if not os.path.exists(config.PIPER_MODEL_PATH):
        print("Downloading Piper model...")
        urllib.request.urlretrieve(config.PIPER_MODEL_URL, config.PIPER_MODEL_PATH)
    if not os.path.exists(config.PIPER_JSON_PATH):
        urllib.request.urlretrieve(
            config.PIPER_MODEL_URL + ".json", config.PIPER_JSON_PATH
        )
    piper_bin = shutil.which("piper")
    if not piper_bin:
        print("[✗] 'piper' not found! Run: pip install piper-tts")
        sys.exit(1)
    return piper_bin


def load_knowledge():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.txt")
    try:
        with open(path, "r") as f:
            kb_content = f.read().strip()
            print(f"[✓ Knowledge base loaded ({len(kb_content)} chars)]")
    except FileNotFoundError:
        print(f"[✗] knowledge_base.txt not found at {path}")
        sys.exit(1)

    system_prompt = config.SYSTEM_PROMPT_TEMPLATE.format(knowledge_base=kb_content)
    if config.DEBUG:
        print(f"[✓ System prompt built ({len(system_prompt)} chars)]")
    return system_prompt


# ─────────────────────────────────────────────
# TTS WORKER THREAD
# ─────────────────────────────────────────────
def tts_worker(piper_tts: PersistentPiper):
    try:
        out_stream = sd.OutputStream(
            samplerate=config.PIPER_SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        out_stream.start()
        print("[✓ Audio output stream opened]")
    except Exception as e:
        print(f"[✗ Audio output error: {e}]")
        traceback.print_exc()
        return

    while True:
        try:
            text = tts_queue.get(timeout=0.5)
        except queue.Empty:
            if get_shutdown():
                break
            continue

        if text == "<SHUTDOWN>":
            break

        if get_interrupt() or get_shutdown():
            continue

        set_agent_speaking(True)
        try:
            t0 = time.time()
            raw_audio = piper_tts.synthesize(text)
            synth_time = time.time() - t0

            if get_interrupt() or get_shutdown() or not raw_audio or len(raw_audio) < 2:
                set_agent_speaking(False)
                continue

            audio_i16 = np.frombuffer(raw_audio, dtype=np.int16).copy()
            audio_f32 = audio_i16.astype(np.float32) / 32768.0
            duration  = len(audio_f32) / config.PIPER_SAMPLE_RATE

            print(f" [TTS {synth_time:.2f}s → {duration:.1f}s]", end="", flush=True)

            chunk_size = 1024
            for i in range(0, len(audio_f32), chunk_size):
                if get_interrupt() or get_shutdown():
                    if config.DEBUG:
                        print(f"\n  [TTS playback stopped at {i}/{len(audio_f32)}]")
                    break
                chunk = audio_f32[i : i + chunk_size].copy()
                out_stream.write(chunk.reshape(-1, 1))

                # ── Record agent audio ──
                rec = get_recorder()
                if rec:
                    rec.write(chunk, source_sr=config.PIPER_SAMPLE_RATE)

        except Exception as e:
            print(f"\n[TTS Error: {e}]")
            traceback.print_exc()

        if get_interrupt():
            piper_tts.drain()
            drained = 0
            while not tts_queue.empty():
                try:
                    tts_queue.get_nowait()
                    drained += 1
                except queue.Empty:
                    break
            if config.DEBUG and drained:
                print(f"  [TTS drained {drained} queued items]")
            set_interrupt(False)

        set_agent_speaking(False)

    try:
        out_stream.stop()
        out_stream.close()
    except Exception:
        pass
    piper_tts.close()
    print("[✓ TTS worker stopped]")


# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device: {device}]")

    stt = STTEngine(config.WHISPER_MODEL, device)

    vad_model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    print("[✓ VAD loaded]")

    print(f"[LLM] Loading {config.LLM_FILENAME}...")
    llm_path = hf_hub_download(
        repo_id=config.LLM_REPO_ID,
        filename=config.LLM_FILENAME,
    )
    llm = Llama(
        model_path=llm_path,
        n_gpu_layers=-1,
        n_ctx=2048,
        verbose=False,
    )
    print("[✓ LLM loaded]")

    return stt, vad_model, llm


# ─────────────────────────────────────────────
# GRACEFUL SHUTDOWN
# ─────────────────────────────────────────────
def graceful_shutdown(piper_tts, tts_thread):
    print("\n[Shutting down gracefully...]")
    set_shutdown(True)
    set_interrupt(True)

    try:
        tts_queue.put_nowait("<SHUTDOWN>")
    except queue.Full:
        pass

    if tts_thread and tts_thread.is_alive():
        tts_thread.join(timeout=3)
        if tts_thread.is_alive():
            print("[⚠ TTS thread didn't stop in time]")

    # Save recording if active
    rec = get_recorder()
    if rec:
        rec.save()

    print("[✓ Shutdown complete]")


# ─────────────────────────────────────────────
# DEFLECTION HANDLER
# ─────────────────────────────────────────────
def handle_deflection(piper_tts, tts_thread):
    print("\n[📞 Transferring to Human Agent...]")

    wait_start = time.time()
    while get_agent_speaking():
        time.sleep(0.05)
        if time.time() - wait_start > 10:
            break

    tts_queue.put("Let me connect you with a human agent now. Please hold.")

    wait_start = time.time()
    while get_agent_speaking() or not tts_queue.empty():
        time.sleep(0.05)
        if time.time() - wait_start > 15:
            break

    time.sleep(1)
    graceful_shutdown(piper_tts, tts_thread)
    sys.exit(0)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    # ── Parse CLI flags ──
    record_mode = "--record" in sys.argv

    # ── Init ──
    piper_bin     = download_piper_model()
    system_prompt = load_knowledge()
    stt, vad_model, llm = load_models()
    piper_tts     = PersistentPiper(piper_bin, config.PIPER_MODEL_PATH)

    # ── Recording ──
    if record_mode:
        from recorder import CallRecorder
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        rec = CallRecorder(
            filename=f"demo_{timestamp}.wav",
            sample_rate=config.SAMPLE_RATE,
        )
        set_recorder(rec)

    # ── Show mic info ──
    if config.MIC_DEVICE is not None:
        dev_info = sd.query_devices(config.MIC_DEVICE)
        print(f"[🎤 Using mic: [{config.MIC_DEVICE}] {dev_info['name']}]")
    else:
        dev_info = sd.query_devices(sd.default.device[0])
        print(f"[🎤 Using default mic: [{sd.default.device[0]}] {dev_info['name']}]")

    # Warm up TTS
    print("[Warming up TTS...]")
    piper_tts.synthesize("Warmup.")
    piper_tts.synthesize("Ready.")
    print("[✓ TTS warmed up]")

    # Start TTS thread
    tts_thread = threading.Thread(target=tts_worker, args=(piper_tts,), daemon=True)
    tts_thread.start()

    # Signal handler
    def signal_handler(sig, frame):
        graceful_shutdown(piper_tts, tts_thread)
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)

    # Mic callback
    def audio_cb(indata, frames, t, status):
        if not get_shutdown():
            audio_queue.put(indata.copy())
            # Record mic audio in real-time
            rec = get_recorder()
            if rec:
                rec.write(indata.copy().flatten())

    # Chat state
    chat_history    = [{"role": "system", "content": system_prompt}]
    speech_buffer   = []
    is_speaking     = False
    silence_counter = 0

    print("\n" + "=" * 55)
    print(f"  🎙️  {config.AGENT_NAME} — READY")
    if record_mode:
        print(f"  🔴 RECORDING MODE")
    print("=" * 55 + "\n")

    with sd.InputStream(
        samplerate=config.SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=config.CHUNK_SIZE,
        callback=audio_cb,
        device=config.MIC_DEVICE,
    ):
        time.sleep(0.3)
        tts_queue.put(config.WELCOME_MESSAGE)
        print(f"\033[92mAgent:\033[0m {config.WELCOME_MESSAGE}\n")

        try:
            while not get_shutdown():
                try:
                    chunk = audio_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                audio_tensor = torch.from_numpy(chunk.flatten())
                speech_prob  = vad_model(audio_tensor, config.SAMPLE_RATE).item()

                # ──── BARGE-IN ────
                if speech_prob > config.VAD_THRESHOLD:
                    if get_agent_speaking() and not get_interrupt():
                        print("\n[🛑 INTERRUPTED!]")
                        set_interrupt(True)
                    if not is_speaking:
                        print("\n[🎤 Listening...]")
                    is_speaking     = True
                    silence_counter = 0
                    speech_buffer.append(chunk)

                elif is_speaking:
                    silence_counter += 1
                    speech_buffer.append(chunk)

                    if silence_counter > config.SILENCE_LIMIT:
                        is_speaking = False

                        wait_start = time.time()
                        while get_agent_speaking():
                            time.sleep(0.01)
                            if time.time() - wait_start > 5.0:
                                print("[⚠ TTS stuck, force reset]")
                                reset_state()
                                break

                        if get_interrupt():
                            if config.DEBUG:
                                print("  [main] clearing interrupt flag")
                            set_interrupt(False)

                        while not audio_queue.empty():
                            try:
                                audio_queue.get_nowait()
                            except queue.Empty:
                                break

                        # ──── 1. TRANSCRIBE ────
                        full_audio = np.concatenate(speech_buffer).flatten()
                        speech_buffer = []
                        user_text = stt.transcribe(full_audio)

                        if not user_text:
                            if config.DEBUG:
                                print("  [main] empty transcription, skipping")
                            continue

                        hallucination_phrases = [
                            "thank you", "thanks for watching",
                            "subscribe", "bye", "you",
                        ]
                        if (len(user_text.split()) <= 3 and
                            user_text.lower().strip(".!?, ") in hallucination_phrases):
                            if config.DEBUG:
                                print(f"  [main] filtered hallucination: '{user_text}'")
                            continue

                        print(f"\033[94mUser:\033[0m {user_text}")
                        chat_history.append({"role": "user", "content": user_text})

                        # ──── 2. GENERATE RESPONSE ────
                        print("\033[92mAgent:\033[0m ", end="", flush=True)

                        try:
                            stream = llm.create_chat_completion(
                                messages=chat_history,
                                max_tokens=config.LLM_MAX_TOKENS,
                                stream=True,
                                temperature=config.LLM_TEMPERATURE,
                            )
                        except Exception as e:
                            print(f"\n[LLM Error: {e}]")
                            traceback.print_exc()
                            chat_history.pop()
                            continue

                        sentence_buffer = ""
                        full_response   = ""
                        was_interrupted = False

                        try:
                            for tok in stream:
                                if get_interrupt() or get_shutdown():
                                    was_interrupted = True
                                    if config.DEBUG:
                                        print("\n  [main] LLM stream interrupted")
                                    break

                                delta = tok["choices"][0].get("delta", {})
                                if "content" in delta:
                                    txt = delta["content"]
                                    display = txt.replace("<DEFLECT>", "")
                                    print(display, end="", flush=True)

                                    sentence_buffer += txt
                                    full_response   += txt

                                    if any(p in txt for p in [".", "*", "?", "!", "\n"]):
                                        clean = clean_for_tts(sentence_buffer)
                                        if clean:
                                            tts_queue.put(clean)
                                        sentence_buffer = ""

                        except Exception as e:
                            print(f"\n[LLM Stream Error: {e}]")
                            traceback.print_exc()
                            was_interrupted = True

                        if sentence_buffer.strip() and not was_interrupted:
                            clean = clean_for_tts(sentence_buffer)
                            if clean:
                                tts_queue.put(clean)

                        print()

                        # ──── 3. UPDATE HISTORY ────
                        if was_interrupted:
                            chat_history.pop()
                            print("  [main] ⚠ interrupted — discarded from history")
                        elif full_response.strip():
                            chat_history.append({
                                "role": "assistant",
                                "content": full_response,
                            })
                            if config.DEBUG:
                                print(f"  [history] {len(chat_history)} messages")
                        else:
                            chat_history.pop()
                            print("  [main] ⚠ empty response — discarded")

                        # ──── 4. DEFLECTION CHECK ────
                        if not was_interrupted and full_response.strip():
                            should_deflect = (
                                "<DEFLECT>" in full_response
                                or is_refusal(full_response)
                            )
                            if should_deflect:
                                handle_deflection(piper_tts, tts_thread)

        except Exception as e:
            print(f"\n[Fatal Error: {e}]")
            traceback.print_exc()
        finally:
            graceful_shutdown(piper_tts, tts_thread)


if __name__ == "__main__":
    main()