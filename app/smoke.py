"""Smoke test: no web server. Proves each stage and prints timings.

.venv\\Scripts\\python.exe app\\smoke.py "what is a neural network"
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)


def main(text: str):
    t = time.time()
    from kokoro_onnx import Kokoro
    import soundfile as sf

    k = Kokoro(str(ROOT / "models/kokoro-v1.0.onnx"), str(ROOT / "models/voices-v1.0.bin"))
    samples, sr = k.create(text, voice="af_heart", speed=1.0, lang="en-us")
    wav = OUT / "smoke.wav"
    sf.write(str(wav), samples, sr)
    print(f"tts   {time.time()-t:5.2f}s  {len(samples)/sr:.2f}s audio -> {wav}")

    t = time.time()
    from ampixa_talkinghead import Avatar

    av = Avatar(str(ROOT / "assets/face.jpg"))
    print(f"face  {time.time()-t:5.2f}s  backend={av.backend}")

    t = time.time()
    mp4 = OUT / "smoke.mp4"
    av.speak(str(wav), str(mp4), head_motion=1.0, gestures="auto")
    print(f"video {time.time()-t:5.2f}s  {av.last_stats} -> {mp4}")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "Hello, I am awake and I can see the room.")
