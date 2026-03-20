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
from tts_engine import GPUPiperTTS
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

def is_on_topic(text: str) -> bool:
    """Check if user's question is related to Wise or is a normal conversational phrase."""
    lower = text.lower().strip(".!?, ")

    # Allow greetings and conversational phrases
    for phrase in config.ALLOW_PHRASES:
        if lower == phrase or lower.startswith(phrase):
            return True

    # Check for Wise-related keywords
    lower_full = text.lower()
    for kw in config.WISE_KEYWORDS:
        if kw in lower_full:
            return True

    return False

# ─────────────────────────────────────────────
# TTS WORKER — with timing
# ─────────────────────────────────────────────

# Shared timestamp: when TTS worker receives text and starts synthesis
tts_receive_time = None
tts_time_lock = threading.Lock()

def set_tts_receive_time(t):
    global tts_receive_time
    with tts_time_lock:
        tts_receive_time = t

def get_tts_receive_time():
    with tts_time_lock:
        return tts_receive_time


def tts_worker(piper_tts: GPUPiperTTS):
    try:
        out_stream = sd.OutputStream(
            samplerate=config.TTS_SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        out_stream.start()
        print("[✓ Audio output stream opened]")
    except Exception as e:
        print(f"[✗ Audio output error: {e}]")
        traceback.print_exc()
        return

    first_chunk_of_turn = True  # Track first audio chunk per turn

    while True:
        try:
            text = tts_queue.get(timeout=0.5)
        except queue.Empty:
            if get_shutdown():
                break
            continue

        if text == "<SHUTDOWN>":
            break

        if text == "<NEW_TURN>":
            first_chunk_of_turn = True
            continue

        if get_interrupt() or get_shutdown():
            continue

        set_agent_speaking(True)
        try:
            t_recv = time.time()
            set_tts_receive_time(t_recv)

            t0 = time.time()
            raw_audio = piper_tts.synthesize(text)
            synth_time = time.time() - t0

            if get_interrupt() or get_shutdown() or not raw_audio or len(raw_audio) < 2:
                set_agent_speaking(False)
                continue

            audio_i16 = np.frombuffer(raw_audio, dtype=np.int16).copy()
            audio_f32 = audio_i16.astype(np.float32) / 32768.0
            duration  = len(audio_f32) / config.TTS_SAMPLE_RATE

            timing_str = f" [TTS synth:{synth_time:.2f}s → audio:{duration:.1f}s"
            if first_chunk_of_turn:
                timing_str += " ◄ FIRST"
            timing_str += "]"
            print(timing_str, end="", flush=True)

            chunk_size = 1024
            for i in range(0, len(audio_f32), chunk_size):
                if get_interrupt() or get_shutdown():
                    if config.DEBUG:
                        print(f"\n  [TTS playback stopped at {i}/{len(audio_f32)}]")
                    break
                chunk = audio_f32[i : i + chunk_size].copy()
                out_stream.write(chunk.reshape(-1, 1))

                if first_chunk_of_turn and i == 0:
                    first_chunk_of_turn = False

                rec = get_recorder()
                if rec:
                    rec.write(chunk, source_sr=config.TTS_SAMPLE_RATE)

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

    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[GPU: {gpu_name} | VRAM: {vram_total:.1f} GB]")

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
    record_mode = "--record" in sys.argv

    system_prompt = load_knowledge()
    stt, vad_model, llm = load_models()

    piper_tts = GPUPiperTTS(use_cuda=config.TTS_USE_CUDA)

    if record_mode:
        from recorder import CallRecorder
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        rec = CallRecorder(
            filename=f"demo_{timestamp}.wav",
            sample_rate=config.SAMPLE_RATE,
        )
        set_recorder(rec)

    if config.MIC_DEVICE is not None:
        dev_info = sd.query_devices(config.MIC_DEVICE)
        print(f"[🎤 Mic: [{config.MIC_DEVICE}] {dev_info['name']}]")
    else:
        dev_info = sd.query_devices(sd.default.device[0])
        print(f"[🎤 Mic: [{sd.default.device[0]}] {dev_info['name']}]")

    print("[Warming up TTS...]")
    piper_tts.synthesize("Warmup.")
    piper_tts.synthesize("System ready.")
    print("[✓ TTS warmed up]")

    # ══════════════════════════════════════════════════
    # LLM WARMUP — pre-process system prompt KV cache
    # Without this, first query pays ~8s penalty
    # ══════════════════════════════════════════════════
    print("[Warming up LLM...]")
    t_warm = time.time()
    warmup_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "Hello"},
    ]
    try:
        warmup_resp = llm.create_chat_completion(
            messages=warmup_messages,
            max_tokens=1,
            temperature=0.0,
        )
        warmup_ms = (time.time() - t_warm) * 1000
        print(f"[✓ LLM warmed up ({warmup_ms:.0f}ms — KV cache primed)]")
    except Exception as e:
        print(f"[⚠ LLM warmup failed: {e}]")

    tts_thread = threading.Thread(target=tts_worker, args=(piper_tts,), daemon=True)
    tts_thread.start()

    def signal_handler(sig, frame):
        graceful_shutdown(piper_tts, tts_thread)
        sys.exit(0)
    signal.signal(signal.SIGINT, signal_handler)

    def audio_cb(indata, frames, t, status):
        if not get_shutdown():
            audio_queue.put(indata.copy())
            rec = get_recorder()
            if rec:
                rec.write(indata.copy().flatten())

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

                        # ═══════════════════════════════════════════
                        # T0: USER STOPPED SPEAKING
                        # ═══════════════════════════════════════════
                        t_silence = time.time()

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

                        # ═══════════════════════════════════════════
                        # T1: STT START
                        # ═══════════════════════════════════════════
                        t_stt_start = time.time()
                        full_audio = np.concatenate(speech_buffer).flatten()
                        speech_buffer = []
                        user_text = stt.transcribe(full_audio)
                        t_stt_end = time.time()

                        # ═══════════════════════════════════════════
                        # T2: STT DONE
                        # ═══════════════════════════════════════════
                        stt_latency = t_stt_end - t_stt_start
                        silence_to_stt = t_stt_start - t_silence

                        if not user_text:
                            if config.DEBUG:
                                print(f"  [main] empty transcription (STT took {stt_latency:.2f}s)")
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
                        

                        # ═══════════════════════════════════════════
                        # T3: LLM START
                        # ═══════════════════════════════════════════
                        if not is_on_topic(user_text):
                            print(f"\033[92mAgent:\033[0m {config.OFF_TOPIC_RESPONSE}")
                            chat_history.append({"role": "user", "content": user_text})
                            chat_history.append({"role": "assistant", "content": config.OFF_TOPIC_RESPONSE})
                            tts_queue.put("<NEW_TURN>")
                            tts_queue.put(config.OFF_TOPIC_RESPONSE)
                            if config.DEBUG:
                                print(f"  [topic guard] OFF-TOPIC detected → deflecting")
                            handle_deflection(piper_tts, tts_thread)
                            # handle_deflection calls sys.exit, won't reach here

                        chat_history.append({"role": "user", "content": user_text})
                        t_llm_start = time.time()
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
                        t_ttft          = None
                        t_first_tts     = None
                        token_count     = 0
                        first_chunk_sent = False

                        # Signal TTS worker: new turn
                        tts_queue.put("<NEW_TURN>")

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
                                    token_count += 1

                                    # ═══════════════════════════════
                                    # T4: FIRST TOKEN
                                    # ═══════════════════════════════
                                    if t_ttft is None:
                                        t_ttft = time.time()

                                    display = txt.replace("<DEFLECT>", "")
                                    print(display, end="", flush=True)

                                    sentence_buffer += txt
                                    full_response   += txt

                                    # ═══════════════════════════════════════
                                    # SMART CHUNKING (fixed)
                                    # ═══════════════════════════════════════
                                    words_in_buf = len(sentence_buffer.split())
                                    hit_sentence_end = any(p in txt for p in ".?!\n")

                                    should_flush = False

                                    if hit_sentence_end:
                                        # Always flush on sentence-ending punctuation
                                        should_flush = True

                                    elif not first_chunk_sent:
                                        # First chunk: flush at clause boundary
                                        # FIX: check current TOKEN for clause punctuation,
                                        # not buffer end (which misses commas once next word arrives)
                                        if words_in_buf >= config.FIRST_CHUNK_MIN_WORDS:
                                            if any(c in txt for c in ",:;—"):
                                                should_flush = True

                                        # Force-split if we've accumulated too many words
                                        if words_in_buf >= config.FIRST_CHUNK_FORCE_WORDS:
                                            should_flush = True

                                    if should_flush:
                                        clean = clean_for_tts(sentence_buffer)
                                        if clean:
                                            if t_first_tts is None:
                                                t_first_tts = time.time()
                                            tts_queue.put(clean)
                                            first_chunk_sent = True
                                        sentence_buffer = ""
                                    # ═══════════════════════════════════════
                                    # END SMART CHUNKING
                                    # ═══════════════════════════════════════

                        except Exception as e:
                            print(f"\n[LLM Stream Error: {e}]")
                            traceback.print_exc()
                            was_interrupted = True

                        # Flush any remaining text
                        if sentence_buffer.strip() and not was_interrupted:
                            clean = clean_for_tts(sentence_buffer)
                            if clean:
                                if t_first_tts is None:
                                    t_first_tts = time.time()
                                tts_queue.put(clean)

                        t_llm_end = time.time()

                        # ═══════════════════════════════════════════
                        # TIMING SUMMARY
                        # ═══════════════════════════════════════════
                        print()
                        if config.DEBUG and not was_interrupted:
                            ttft_ms = (t_ttft - t_llm_start) * 1000 if t_ttft else 0
                            first_tts_ms = (t_first_tts - t_silence) * 1000 if t_first_tts else 0
                            llm_total = t_llm_end - t_llm_start
                            total_latency = (t_first_tts or t_llm_end) - t_silence

                            # Estimate real perceived latency (includes TTS synth time)
                            first_chunk_words = "N/A"

                            print(f"  ┌─ ⏱️  PIPELINE TIMING ─────────────────────")
                            print(f"  │ Silence → STT start:  {silence_to_stt*1000:6.0f} ms")
                            print(f"  │ STT inference:         {stt_latency*1000:6.0f} ms")
                            print(f"  │ LLM TTFT:              {ttft_ms:6.0f} ms")
                            print(f"  │ LLM total:             {llm_total*1000:6.0f} ms  ({token_count} tokens)")
                            print(f"  │ First chunk to TTS:    {first_tts_ms:6.0f} ms")
                            print(f"  │ ─────────────────────────────────────────")
                            print(f"  │ 🎯 TOTAL LATENCY:      {total_latency*1000:6.0f} ms  (silence → first TTS)")
                            print(f"  └────────────────────────────────────────────")

                        # ──── UPDATE HISTORY ────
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

                        # ──── DEFLECTION CHECK ────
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