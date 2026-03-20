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
from tts_engine import TTSEngine
from stt_engine import STTEngine

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def is_refusal(text: str) -> bool:
    lower = text.lower()
    return any(p in lower for p in config.REFUSAL_PHRASES)


def is_on_topic(text: str) -> bool:
    """Check if user input is Wise-related or a normal conversational phrase."""
    lower = text.lower().strip(".!?, ")
    for phrase in config.ALLOW_PHRASES:
        if lower == phrase or lower.startswith(phrase):
            return True
    for kw in config.WISE_KEYWORDS:
        if kw in text.lower():
            return True
    return False


def clean_for_tts(text: str) -> str:
    """Strip markdown and formatting artifacts before sending to TTS."""
    text = text.replace("<DEFLECT>", "")
    text = re.sub(r'\*{1,3}(.+?)\*{1,3}', r'\1', text)
    text = re.sub(r'#{1,6}\s*', '', text)
    text = re.sub(r'^\s*[-*•]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = text.replace('`', '')
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_knowledge() -> str:
    """Load knowledge base and build system prompt."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_base.txt")
    try:
        with open(path, "r") as f:
            kb_content = f.read().strip()
            print(f"[✓ Knowledge base loaded ({len(kb_content)} chars)]")
    except FileNotFoundError:
        print(f"[✗] knowledge_base.txt not found at {path}")
        sys.exit(1)
    return config.SYSTEM_PROMPT_TEMPLATE.format(knowledge_base=kb_content)


# ─────────────────────────────────────────────
# TTS WORKER
# ─────────────────────────────────────────────
def tts_worker(tts: TTSEngine):
    try:
        out_stream = sd.OutputStream(
            samplerate=config.TTS_SAMPLE_RATE, channels=1, dtype="float32",
        )
        out_stream.start()
        print("[✓ Audio output stream opened]")
    except Exception as e:
        print(f"[✗ Audio output error: {e}]")
        return

    first_chunk_of_turn = True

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
            t0 = time.time()
            raw_audio = tts.synthesize(text)
            synth_time = time.time() - t0

            if get_interrupt() or get_shutdown() or not raw_audio or len(raw_audio) < 2:
                set_agent_speaking(False)
                continue

            audio_i16 = np.frombuffer(raw_audio, dtype=np.int16).copy()
            audio_f32 = audio_i16.astype(np.float32) / 32768.0
            duration = len(audio_f32) / config.TTS_SAMPLE_RATE

            tag = " ◄ FIRST" if first_chunk_of_turn else ""
            print(f" [TTS {synth_time:.2f}s → {duration:.1f}s{tag}]", end="", flush=True)

            chunk_size = 1024
            for i in range(0, len(audio_f32), chunk_size):
                if get_interrupt() or get_shutdown():
                    break
                chunk = audio_f32[i:i + chunk_size].copy()
                out_stream.write(chunk.reshape(-1, 1))
                if first_chunk_of_turn and i == 0:
                    first_chunk_of_turn = False
                rec = get_recorder()
                if rec:
                    rec.write(chunk, source_sr=config.TTS_SAMPLE_RATE)

        except Exception as e:
            print(f"\n[TTS Error: {e}]")

        if get_interrupt():
            tts.drain()
            drained = 0
            while not tts_queue.empty():
                try:
                    tts_queue.get_nowait()
                    drained += 1
                except queue.Empty:
                    break
            if drained:
                print(f"  [TTS drained {drained} queued items]")
            set_interrupt(False)

        set_agent_speaking(False)

    try:
        out_stream.stop()
        out_stream.close()
    except Exception:
        pass
    tts.close()
    print("[✓ TTS worker stopped]")


# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device: {device}]")
    if device == "cuda":
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[GPU: {gpu} | VRAM: {vram:.1f} GB]")

    stt = STTEngine(config.WHISPER_MODEL, device)

    vad_model, _ = torch.hub.load(
        repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True,
    )
    print("[✓ VAD loaded]")

    print(f"[LLM] Loading {config.LLM_FILENAME}...")
    llm_path = hf_hub_download(repo_id=config.LLM_REPO_ID, filename=config.LLM_FILENAME)
    llm = Llama(model_path=llm_path, n_gpu_layers=-1, n_ctx=2048, verbose=False)
    print("[✓ LLM loaded]")

    return stt, vad_model, llm


# ─────────────────────────────────────────────
# SHUTDOWN & DEFLECTION
# ─────────────────────────────────────────────
def graceful_shutdown(tts_engine, tts_thread):
    print("\n[Shutting down...]")
    set_shutdown(True)
    set_interrupt(True)
    try:
        tts_queue.put_nowait("<SHUTDOWN>")
    except queue.Full:
        pass
    if tts_thread and tts_thread.is_alive():
        tts_thread.join(timeout=3)
    rec = get_recorder()
    if rec:
        rec.save()
    print("[✓ Shutdown complete]")


def handle_deflection(tts_engine, tts_thread):
    """Transfer to human agent and exit."""
    print("\n[📞 Transferring to Human Agent...]")
    wait_start = time.time()
    while get_agent_speaking() and time.time() - wait_start < 10:
        time.sleep(0.05)

    tts_queue.put("Let me connect you with a human agent now. Please hold.")

    wait_start = time.time()
    while (get_agent_speaking() or not tts_queue.empty()) and time.time() - wait_start < 15:
        time.sleep(0.05)

    time.sleep(1)
    graceful_shutdown(tts_engine, tts_thread)
    sys.exit(0)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    system_prompt = load_knowledge()
    stt, vad_model, llm = load_models()
    tts = TTSEngine(use_cuda=config.TTS_USE_CUDA)

    # Optional recording
    if "--record" in sys.argv:
        from recorder import CallRecorder
        rec = CallRecorder(
            filename=f"demo_{time.strftime('%Y%m%d_%H%M%S')}.wav",
            sample_rate=config.SAMPLE_RATE,
        )
        set_recorder(rec)

    # Mic info
    if config.MIC_DEVICE is not None:
        dev = sd.query_devices(config.MIC_DEVICE)
        print(f"[🎤 Mic: [{config.MIC_DEVICE}] {dev['name']}]")
    else:
        dev = sd.query_devices(sd.default.device[0])
        print(f"[🎤 Mic: [{sd.default.device[0]}] {dev['name']}]")

    # Warmups
    print("[Warming up TTS...]")
    tts.synthesize("Warmup.")
    tts.synthesize("System ready.")
    print("[✓ TTS warmed up]")

    print("[Warming up LLM...]")
    t_warm = time.time()
    try:
        llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Hello"},
            ],
            max_tokens=1, temperature=0.0,
        )
        print(f"[✓ LLM warmed up ({(time.time()-t_warm)*1000:.0f}ms)]")
    except Exception as e:
        print(f"[⚠ LLM warmup failed: {e}]")

    # Start TTS thread
    tts_thread = threading.Thread(target=tts_worker, args=(tts,), daemon=True)
    tts_thread.start()

    signal.signal(signal.SIGINT, lambda s, f: (graceful_shutdown(tts, tts_thread), sys.exit(0)))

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
    if "--record" in sys.argv:
        print("  🔴 RECORDING MODE")
    print("=" * 55 + "\n")

    with sd.InputStream(
        samplerate=config.SAMPLE_RATE, channels=1, dtype="float32",
        blocksize=config.CHUNK_SIZE, callback=audio_cb, device=config.MIC_DEVICE,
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
                speech_prob = vad_model(audio_tensor, config.SAMPLE_RATE).item()

                # ── Voice detected ──
                if speech_prob > config.VAD_THRESHOLD:
                    if get_agent_speaking() and not get_interrupt():
                        print("\n[🛑 INTERRUPTED!]")
                        set_interrupt(True)
                    if not is_speaking:
                        print("\n[🎤 Listening...]")
                    is_speaking = True
                    silence_counter = 0
                    speech_buffer.append(chunk)

                # ── Silence after speech ──
                elif is_speaking:
                    silence_counter += 1
                    speech_buffer.append(chunk)

                    if silence_counter > config.SILENCE_LIMIT:
                        is_speaking = False
                        t_silence = time.time()

                        # Wait for any ongoing TTS to finish
                        wait_start = time.time()
                        while get_agent_speaking():
                            time.sleep(0.01)
                            if time.time() - wait_start > 5.0:
                                reset_state()
                                break

                        if get_interrupt():
                            set_interrupt(False)

                        # Drain stale audio
                        while not audio_queue.empty():
                            try:
                                audio_queue.get_nowait()
                            except queue.Empty:
                                break

                        # ── STT ──
                        t_stt = time.time()
                        full_audio = np.concatenate(speech_buffer).flatten()
                        speech_buffer = []
                        user_text = stt.transcribe(full_audio)
                        stt_ms = (time.time() - t_stt) * 1000

                        if not user_text:
                            continue

                        # Filter STT hallucinations
                        if (len(user_text.split()) <= 3 and
                            user_text.lower().strip(".!?, ") in config.HALLUCINATION_PHRASES):
                            continue

                        print(f"\033[94mUser:\033[0m {user_text}")

                        # ── Topic guard ──
                        if not is_on_topic(user_text):
                            print(f"\033[92mAgent:\033[0m {config.OFF_TOPIC_RESPONSE}")
                            chat_history.append({"role": "user", "content": user_text})
                            chat_history.append({"role": "assistant", "content": config.OFF_TOPIC_RESPONSE})
                            tts_queue.put("<NEW_TURN>")
                            tts_queue.put(config.OFF_TOPIC_RESPONSE)
                            handle_deflection(tts, tts_thread)

                        chat_history.append({"role": "user", "content": user_text})

                        # ── LLM inference ──
                        t_llm = time.time()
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
                            chat_history.pop()
                            continue

                        sentence_buf     = ""
                        full_response    = ""
                        was_interrupted  = False
                        t_ttft           = None
                        t_first_tts      = None
                        token_count      = 0
                        first_chunk_sent = False

                        tts_queue.put("<NEW_TURN>")

                        try:
                            for tok in stream:
                                if get_interrupt() or get_shutdown():
                                    was_interrupted = True
                                    break

                                delta = tok["choices"][0].get("delta", {})
                                if "content" not in delta:
                                    continue

                                txt = delta["content"]
                                token_count += 1
                                if t_ttft is None:
                                    t_ttft = time.time()

                                print(txt.replace("<DEFLECT>", ""), end="", flush=True)
                                sentence_buf  += txt
                                full_response += txt

                                # ── Smart chunking ──
                                words = len(sentence_buf.split())
                                hit_end = any(p in txt for p in ".?!\n")
                                should_flush = False

                                if hit_end:
                                    should_flush = True
                                elif not first_chunk_sent:
                                    if words >= config.FIRST_CHUNK_MIN_WORDS and any(c in txt for c in ",:;—"):
                                        should_flush = True
                                    elif words >= config.FIRST_CHUNK_FORCE_WORDS:
                                        should_flush = True

                                if should_flush:
                                    clean = clean_for_tts(sentence_buf)
                                    if clean:
                                        if t_first_tts is None:
                                            t_first_tts = time.time()
                                        tts_queue.put(clean)
                                        first_chunk_sent = True
                                    sentence_buf = ""

                        except Exception as e:
                            print(f"\n[LLM Stream Error: {e}]")
                            was_interrupted = True

                        # Flush remaining text
                        if sentence_buf.strip() and not was_interrupted:
                            clean = clean_for_tts(sentence_buf)
                            if clean:
                                if t_first_tts is None:
                                    t_first_tts = time.time()
                                tts_queue.put(clean)

                        t_llm_end = time.time()

                        # ── Timing summary ──
                        print()
                        if config.DEBUG and not was_interrupted:
                            ttft = (t_ttft - t_llm) * 1000 if t_ttft else 0
                            tts_ms = (t_first_tts - t_silence) * 1000 if t_first_tts else 0
                            llm_ms = (t_llm_end - t_llm) * 1000
                            total = ((t_first_tts or t_llm_end) - t_silence) * 1000

                            print(f"  ┌─ ⏱️  PIPELINE ──────────────────────────")
                            print(f"  │ STT:          {stt_ms:6.0f} ms")
                            print(f"  │ LLM TTFT:     {ttft:6.0f} ms")
                            print(f"  │ LLM total:    {llm_ms:6.0f} ms  ({token_count} tok)")
                            print(f"  │ First → TTS:  {tts_ms:6.0f} ms")
                            print(f"  │ ────────────────────────────────────────")
                            print(f"  │ 🎯 LATENCY:   {total:6.0f} ms")
                            print(f"  └────────────────────────────────────────")

                        # ── Update history ──
                        if was_interrupted:
                            chat_history.pop()
                        elif full_response.strip():
                            chat_history.append({"role": "assistant", "content": full_response})
                        else:
                            chat_history.pop()

                        # ── Deflection check ──
                        if not was_interrupted and full_response.strip():
                            if "<DEFLECT>" in full_response or is_refusal(full_response):
                                handle_deflection(tts, tts_thread)

        except Exception as e:
            print(f"\n[Fatal Error: {e}]")
            traceback.print_exc()
        finally:
            graceful_shutdown(tts, tts_thread)


if __name__ == "__main__":
    main()