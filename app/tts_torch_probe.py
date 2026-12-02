import time
import numpy as np

import torch
print("cuda", torch.cuda.is_available())

from kokoro import KPipeline

t = time.time()
pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")
print("load", round(time.time() - t, 2))

lines = [
    "Sure, I can do that right now.",
    "The second sentence is a bit longer so we can see whether cost scales with duration, and it keeps going a little.",
]
for line in lines:
    t = time.time()
    chunks = []
    for _gs, _ps, audio in pipe(line, voice="af_heart", speed=1.0):
        chunks.append(audio)
    a = np.concatenate([c.numpy() if hasattr(c, "numpy") else c for c in chunks])
    dt = time.time() - t
    print(f"tts {dt:.2f}s for {len(a)/24000:.2f}s audio -> {len(a)/24000/dt:.2f}x realtime")
