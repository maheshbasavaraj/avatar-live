# Aria — live photoreal avatar assistant (local, laptop)

Voice in, voice out, photoreal talking head. Nothing leaves the machine.

```
mic ──► faster-whisper base.en (CPU int8) ──► Ollama gemma4:e2b ──► Kokoro-82M (CUDA) ──► ampixa talkinghead (TensorRT) ──► browser
```

## Run

```bash
.venv/Scripts/python.exe app/server.py      # or run.bat
# open http://127.0.0.1:8770
```

Boot takes ~75 s: whisper, kokoro, avatar, then a warmup turn that absorbs the one-time CUDA
context + HuBERT + TensorRT engine load. Wait for `[avatar] ready` in the log.

Hold the mic button (or hold **Space**) to talk, release to send. Or type and hit Send.

## Measured on this box (RTX 4070 Laptop 8 GB, Ollama resident)

| stage | cost |
|---|---|
| ASR (11.5 s clip) | ~0.7 s |
| LLM first sentence | ~1.5 s (gemma4:e2b, 98 tok/s, `think:false`) |
| TTS per sentence | **0.5 s** (torch Kokoro on CUDA; ~6.4 s on CPU) |
| Render per 4 s clip | 4.8-5.5 s → **45-55 ms/frame** (32 ms alone, slower with Ollama + Kokoro resident) |
| First spoken clip | **~7.5 s** after you stop talking |
| Full 2-sentence turn | **~14.5 s** for ~7 s of speech |

Roughly 2x real time end to end. The face is not the bottleneck — VRAM contention on an 8 GB card is.

## Design decisions worth knowing

- **Sequential, not pipelined.** Kokoro-on-CUDA takes 0.5 s/sentence and shares the GPU with the
  renderer; running TTS and render in parallel made render 2.5 s slower to save 0.5 s. One worker.
- **Kokoro via the torch `kokoro` package on CUDA, not `kokoro-onnx`.** The onnx/int8 path runs
  ~0.9x realtime on CPU, and the CUDA execution provider fails here (`Cannot load symbol
  cudnnCreate`). The torch pipeline hits 7x realtime warm.
- **Warmup at boot.** The first-ever render costs ~18 s (CUDA context, HuBERT, TRT engine load).
  That is spent at startup, not on your first question.
- **Render per sentence, queue in the browser.** Each clip is a complete MP4 with muxed audio; the
  page plays them back to back on `ended`.

## Knobs (env vars)

| var | default | meaning |
|---|---|---|
| `OLLAMA_MODEL` | `gemma4:e2b` | any ollama model |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | |
| `KOKORO_VOICE` | `af_heart` | `af_*` female, `am_*` male, `bf_*`/`bm_*` british |
| `AVATAR_FACE` | `assets/face.jpg` | your photo, frontal, well lit |
| `PORT` | `8770` | |

Swap the face: drop a single frontal photo at `assets/face.jpg` (or set `AVATAR_FACE`).
962x1280 works; larger faces detect better.

## Files

- `app/server.py` — pipeline, sentence buffer, SSE
- `app/static/index.html` — video stage, hold-to-talk mic, captions
- `app/smoke.py`, `app/bench.py`, `app/ttsprobe.py`, `app/tts_torch_probe.py` — stage benchmarks
- `models/` — Kokoro onnx weights (unused now) + voices
- `out/` — generated wav/mp4 per sentence (safe to delete)
- `src-talkinghead/` — upstream clone (examples, reference)

## Known gaps

- No VAD: turn-taking is push-to-talk only (barge-in is supported: pressing mic/Space or sending text interrupts playback and cancels in-flight generation).
- One conversation, no persistence beyond the last 8 messages in RAM.
