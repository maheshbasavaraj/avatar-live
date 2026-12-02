import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
lib = ROOT / ".venv" / "Lib" / "site-packages" / "torch" / "lib"
if lib.exists():
    os.add_dll_directory(str(lib))
os.environ.setdefault("ONNX_PROVIDER", "CUDAExecutionProvider")

import onnxruntime as ort

print("providers", ort.get_available_providers())
from kokoro_onnx import Kokoro

t = time.time()
k = Kokoro(str(ROOT / "models/kokoro-v1.0.int8.onnx"), str(ROOT / "models/voices-v1.0.bin"))
print("load", round(time.time() - t, 2))
for line in [
    "Sure, I can do that right now.",
    "The second sentence is a bit longer so we can see whether cost scales with duration, and it keeps going a little.",
]:
    t = time.time()
    s, sr = k.create(line, voice="af_heart", speed=1.0, lang="en-us")
    dt = time.time() - t
    print(f"tts {dt:.2f}s for {len(s)/sr:.2f}s audio -> {len(s)/sr/dt:.2f}x realtime")
