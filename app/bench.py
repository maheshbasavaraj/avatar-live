"""Warm-loop bench: one avatar instance, three consecutive speaks. Prints per-call split."""
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

from kokoro_onnx import Kokoro
import soundfile as sf
from ampixa_talkinghead import Avatar

lines = [
    "Sure, I can do that right now.",
    "The second sentence is a bit longer so we can see whether cost scales with duration, and it keeps going a little.",
    "Done.",
]

print("loading tts", flush=True)
t = time.time()
k = Kokoro(str(ROOT / "models/kokoro-v1.0.onnx"), str(ROOT / "models/voices-v1.0.bin"))
print(f"  kokoro load {time.time()-t:.2f}s", flush=True)

print("loading avatar", flush=True)
t = time.time()
av = Avatar(str(ROOT / "assets/face.jpg"))
print(f"  avatar load {time.time()-t:.2f}s backend={av.backend}", flush=True)

for i, line in enumerate(lines):
    t0 = time.time()
    samples, sr = k.create(line, voice="af_heart", speed=1.0, lang="en-us")
    wav = OUT / f"bench{i}.wav"
    sf.write(str(wav), samples, sr)
    t_tts = time.time() - t0
    t1 = time.time()
    mp4 = OUT / f"bench{i}.mp4"
    av.speak(str(wav), str(mp4), head_motion=1.0, gestures="auto")
    s = av.last_stats
    print(
        f"call{i}: audio {len(samples)/sr:.2f}s  tts {t_tts:.2f}s  total {time.time()-t1:.2f}s  "
        f"motion {s['audio_motion_s']}s  render {s['render_s']}s  {s['ms_per_frame']} ms/frame",
        flush=True,
    )
