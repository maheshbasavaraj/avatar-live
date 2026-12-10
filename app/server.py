"""Live photoreal avatar assistant.

mic -> faster-whisper -> Ollama (gemma4:e2b) -> Kokoro-82M TTS -> ampixa talkinghead -> browser

Run:  .venv\\Scripts\\python.exe app\\server.py
Open: http://127.0.0.1:8770
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
FACE = Path(os.environ.get("AVATAR_FACE", ROOT / "assets" / "face.jpg"))
MODELS = ROOT / "models"

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e2b")
VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
KOKORO_MODEL = Path(os.environ.get("KOKORO_MODEL", MODELS / "kokoro-v1.0.int8.onnx"))
PORT = int(os.environ.get("PORT", "8770"))

SYSTEM = (
    "You are Aria, a warm, quick-witted voice assistant living on the user's laptop. "
    "You are spoken aloud, so: 1-2 short sentences, plain words, no markdown, no lists, "
    "no emoji, no stage directions. Answer the question directly."
)

app = FastAPI()
print_lock = threading.Lock()

# Kokoro runs on CPU: the render thread already owns the GPU, and CUDA EP needs a
# matching cuDNN that this box does not have. Pinning the provider skips the failed probes.
os.environ.setdefault("ONNX_PROVIDER", "CPUExecutionProvider")


def log(*a):
    with print_lock:
        print("[avatar]", *a, flush=True)


# ---------------------------------------------------------------- models


class Brain:
    """Ollama chat, streamed sentence by sentence."""

    def __init__(self):
        self.client = httpx.Client(timeout=None)

    def stream(self, history: list[dict]):
        payload = {
            "model": MODEL,
            "think": False,
            "stream": True,
            "messages": [{"role": "system", "content": SYSTEM}] + history,
            "options": {"temperature": 0.6, "num_predict": 220, "top_p": 0.95},
        }
        with self.client.stream("POST", f"{OLLAMA}/api/chat", json=payload) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if chunk.get("done"):
                    break

    def warm(self):
        try:
            self.client.post(
                f"{OLLAMA}/api/chat",
                json={"model": MODEL, "think": False, "stream": False,
                      "messages": [{"role": "user", "content": "hi"}],
                      "options": {"num_predict": 1}},
                timeout=180,
            )
            log("ollama warm")
        except Exception as e:  # noqa: BLE001
            log("ollama warm failed:", e)


class Ears:
    def __init__(self):
        from faster_whisper import WhisperModel

        self.m = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=8)
        log("whisper base.en ready (cpu int8)")

    def transcribe(self, wav: Path) -> str:
        segs, _ = self.m.transcribe(str(wav), beam_size=1, vad_filter=True, language="en")
        return " ".join(s.text.strip() for s in segs).strip()

    @staticmethod
    def to_wav(src: Path, dst: Path) -> Path:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(dst)],
            check=True,
        )
        return dst


class Mouth:
    """Kokoro-82M on CUDA via the torch `kokoro` package: 7x realtime warm vs ~0.9x on CPU."""

    def __init__(self):
        import numpy  # noqa: F401
        import torch
        from kokoro import KPipeline

        t = time.time()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=self.device)
        log(f"kokoro torch ready in {time.time()-t:.1f}s device={self.device}")

    def say(self, text: str, out: Path) -> Path:
        import numpy as np
        import soundfile as sf

        parts = []
        for _gs, _ps, audio in self.pipe(text, voice=VOICE, speed=1.0):
            parts.append(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio))
        if not parts:
            raise ValueError(f"kokoro produced no audio for {text!r}")
        sf.write(str(out), np.concatenate(parts), 24000)
        return out


class Face:
    def __init__(self):
        from ampixa_talkinghead import Avatar

        t = time.time()
        self.avatar = Avatar(str(FACE))
        self.lock = threading.Lock()
        log(f"avatar ready in {time.time()-t:.1f}s backend={self.avatar.backend}")

    def render(self, wav: Path, out: Path) -> dict:
        with self.lock:
            self.avatar.speak(wav, out, head_motion=1.0, gestures="auto")
            return dict(self.avatar.last_stats)


brain: Brain | None = None
ears: Ears | None = None
mouth: Mouth | None = None
face: Face | None = None
HISTORY: list[dict] = []
turn_lock = threading.Lock()
ACTIVE_CANCEL: threading.Event | None = None


def cancel_active_turn() -> bool:
    """Signal any in-flight turn to stop streaming/rendering (barge-in)."""
    with turn_lock:
        if ACTIVE_CANCEL is not None and not ACTIVE_CANCEL.is_set():
            ACTIVE_CANCEL.set()
            return True
    return False


def boot():
    global brain, ears, mouth, face
    brain = Brain()
    threading.Thread(target=brain.warm, daemon=True).start()
    ears = Ears()
    mouth = Mouth()
    face = Face()
    # Warm the whole speech path once: the first render pays CUDA context + HuBERT load
    # + TensorRT engine load, ~15-20 s that must not land on the user's first turn.
    t = time.time()
    wav = OUT / "warmup.wav"
    mp4 = OUT / "warmup.mp4"
    try:
        mouth.say("Okay.", wav)
        face.render(wav, mp4)
        log(f"warmup turn {time.time()-t:.1f}s")
        wav.unlink(missing_ok=True)
        mp4.unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001
        log("warmup failed:", repr(e))
    log("ready")


# ---------------------------------------------------------------- text splitting

SENT_END = re.compile(r"(?<=[.!?])\s+")


class SentenceBuffer:
    def __init__(self, min_len=10, max_len=160):
        self.buf = ""
        self.min_len = min_len
        self.max_len = max_len

    def feed(self, piece: str) -> list[str]:
        self.buf += piece
        out = []
        while True:
            m = SENT_END.search(self.buf)
            if not m:
                break
            head, rest = self.buf[: m.start()], self.buf[m.end():]
            if len(head) >= self.min_len:
                out.append(head.strip())
                self.buf = rest
            else:
                break
        if len(self.buf) > self.max_len:
            cut = self.buf.rfind(", ", 0, self.max_len)
            cut = cut if cut > self.min_len else self.max_len
            out.append(self.buf[:cut].strip())
            self.buf = self.buf[cut:].lstrip(", ")
        return [s for s in out if s]

    def flush(self) -> str:
        s, self.buf = self.buf.strip(), ""
        return s


# ---------------------------------------------------------------- turn


def turn_events(user_text: str | None, audio: Path | None, emit, cancel: threading.Event | None = None):
    """Drive one turn. `emit(ev)` is safe to call from worker threads; order follows render completion."""
    global HISTORY
    cancel = cancel or threading.Event()
    t_start = time.time()
    if audio is not None:
        wav = audio.with_suffix(".16k.wav")
        t0 = time.time()
        Ears.to_wav(audio, wav)
        if cancel.is_set():
            emit({"event": "interrupted"})
            return
        user_text = ears.transcribe(wav)
        log(f"asr {time.time()-t0:.2f}s -> {user_text!r}")
        emit({"event": "heard", "text": user_text})
        if not user_text:
            emit({"event": "error", "text": "did not catch that"})
            return

    HISTORY.append({"role": "user", "content": user_text})
    HISTORY[:] = HISTORY[-8:]

    # One worker, deliberately sequential. Kokoro on CUDA takes ~0.5 s per sentence while the
    # renderer needs the same GPU: overlapping them slows render by ~2.5 s to save 0.5 s.
    jobs: queue.Queue = queue.Queue()
    seen = {"n": 0}
    failure: list[str] = []

    def worker():
        while True:
            sentence = jobs.get()
            if sentence is None or cancel.is_set():
                return
            jid = uuid.uuid4().hex[:10]
            wav = OUT / f"{jid}.wav"
            mp4 = OUT / f"{jid}.mp4"
            t0 = time.time()
            try:
                mouth.say(sentence, wav)
                if cancel.is_set():
                    return
                t_tts = time.time() - t0
                stats = face.render(wav, mp4)
                if cancel.is_set():
                    return
            except Exception as e:  # noqa: BLE001
                failure.append(f"{type(e).__name__}: {e}")
                log("say failed:", repr(e))
                continue
            n = seen["n"]
            seen["n"] = n + 1
            log(f"say[{n}] tts {t_tts:.2f}s render {stats.get('render_s')}s "
                f"{stats.get('ms_per_frame')} ms/frame {sentence!r}")
            emit({
                "event": "sentence",
                "text": sentence,
                "video": f"/media/{mp4.name}",
                "tts_s": round(t_tts, 2),
                "render_s": stats.get("render_s"),
                "first": n == 0,
                "t": round(time.time() - t_start, 2),
            })

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    tb = SentenceBuffer()
    reply_full = []
    for piece in brain.stream(HISTORY):
        if cancel.is_set():
            break
        reply_full.append(piece)
        for sentence in tb.feed(piece):
            if cancel.is_set():
                break
            jobs.put(sentence)
    if not cancel.is_set():
        tail = tb.flush()
        if tail:
            jobs.put(tail)
    jobs.put(None)
    th.join()

    reply = "".join(reply_full).strip()
    if reply:
        HISTORY.append({"role": "assistant", "content": reply})
        HISTORY[:] = HISTORY[-8:]
    if cancel.is_set():
        log("turn interrupted (barge-in)")
        emit({"event": "interrupted"})
        return
    if failure and seen["n"] == 0:
        emit({"event": "error", "text": failure[0]})
        return
    emit({"event": "done", "text": reply, "elapsed": round(time.time() - t_start, 2)})


# ---------------------------------------------------------------- routes


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/media/{name}")
def media(name: str):
    p = OUT / name
    if not p.exists():
        return HTMLResponse("not found", status_code=404)
    return FileResponse(p, media_type="video/mp4" if p.suffix == ".mp4" else "audio/wav")


@app.get("/face")
def face_image():
    return FileResponse(FACE, media_type="image/jpeg")


@app.get("/health")
def health():
    return {
        "face": bool(face), "ears": bool(ears), "mouth": bool(mouth), "brain": bool(brain),
        "model": MODEL, "voice": VOICE, "kokoro": "torch+hexgrad/Kokoro-82M",
        "backend": getattr(getattr(face, "avatar", None), "backend", None),
    }


def sse_response(user_text: str | None, audio: Path | None):
    global ACTIVE_CANCEL
    q: queue.Queue = queue.Queue()
    cancel = threading.Event()
    with turn_lock:
        if ACTIVE_CANCEL is not None:
            ACTIVE_CANCEL.set()
        ACTIVE_CANCEL = cancel

    def emit(ev):
        q.put(ev)

    def runner():
        try:
            turn_events(user_text, audio, emit, cancel=cancel)
        except Exception as e:  # noqa: BLE001
            log("turn failed:", repr(e))
            emit({"event": "error", "text": f"{type(e).__name__}: {e}"})
        finally:
            q.put(None)

    threading.Thread(target=runner, daemon=True).start()

    async def gen():
        while True:
            try:
                ev = q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.02)
                continue
            if ev is None:
                break
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/interrupt")
async def interrupt():
    return {"interrupted": cancel_active_turn()}


@app.post("/turn")
async def turn(file: UploadFile | None = File(None)):
    tmp = None
    if file is not None:
        suffix = Path(file.filename or "in.webm").suffix or ".webm"
        tmp = Path(tempfile.mkstemp(suffix=suffix, dir=str(OUT))[1])
        tmp.write_bytes(await file.read())
    return sse_response(None, tmp)


@app.post("/text")
async def text_turn(payload: dict):
    return sse_response(payload.get("text", ""), None)


if __name__ == "__main__":
    boot()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
