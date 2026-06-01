"""Test fix hypothesis: use the ACCURATE offline paraformer on a sliding window
for live captions, instead of the weak paraformer-zh-streaming model.

Simulates real-time: feed audio in 0.6s chunks; every ~1.5s of new audio,
decode the last WINDOW seconds with the offline model and show the tail as the
'live caption'. Compare against the streaming model on the same stream.
"""
import sys, time
import numpy as np

x = np.fromfile(sys.argv[1], dtype=np.int16).astype(np.float32) / 32768.0
sr = 16000
WINDOW = 8.0          # seconds of context decoded each time
EVERY = 1.5           # decode cadence (s of new audio)

import diarize, stream_asr  # noqa

# offline model WITHOUT spk/punc for speed (pure ASR) — reuse a plain paraformer
from funasr import AutoModel
asr = AutoModel(model="paraformer-zh", vad_model="fsmn-vad", device="cuda", disable_update=True)

def decode_window(buf):
    if len(buf) < int(0.4*sr):
        return ""
    with diarize._lock:
        r = asr.generate(input=buf, fs=sr, batch_size_s=300)
    return (r[0].get("text") or "") if r else ""

print("=== SLIDING-WINDOW OFFLINE (proposed live caption) ===", flush=True)
acc = 0.0
last = 0.0
t0 = time.perf_counter()
ncalls = 0
for i in range(0, len(x), stream_asr.CHUNK):
    acc = (i + stream_asr.CHUNK) / sr
    if acc - last >= EVERY:
        last = acc
        w = x[max(0, int((acc-WINDOW)*sr)):int(acc*sr)]
        s = time.perf_counter()
        txt = decode_window(w)
        ncalls += 1
        print(f"  t={acc:5.1f}s ({(time.perf_counter()-s)*1000:4.0f}ms) … {txt[-40:]}", flush=True)
print(f"  [{ncalls} decodes, avg {(time.perf_counter()-t0)/max(ncalls,1)*1000:.0f}ms/decode]")

print("\n=== STREAMING MODEL (current live caption) ===", flush=True)
cache={}; parts=[]
for i in range(0, len(x), stream_asr.CHUNK):
    c = x[i:i+stream_asr.CHUNK]
    if len(c) < stream_asr.CHUNK: c = np.pad(c,(0,stream_asr.CHUNK-len(c)))
    t = stream_asr.transcribe_chunk(c, cache, is_final=(i+stream_asr.CHUNK>=len(x)), dev="cuda")
    if t: parts.append(t)
print("  FULL:", "".join(parts))
