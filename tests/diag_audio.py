"""Diagnose ASR accuracy on a captured track: audio stats + offline vs streaming."""
import sys
import numpy as np

path = sys.argv[1]
raw = np.fromfile(path, dtype=np.int16)
x = raw.astype(np.float32) / 32768.0
sr = 16000
dur = len(x) / sr
rms = float(np.sqrt(np.mean(x**2)))
peak = float(np.max(np.abs(x)))
clip = float(np.mean(np.abs(raw) >= 32700))
# crude silence: fraction of 20ms frames below -45 dBFS
fr = 320
frames = x[:len(x)//fr*fr].reshape(-1, fr)
fe = np.sqrt(np.mean(frames**2, axis=1) + 1e-9)
silence = float(np.mean(fe < 10**(-45/20)))
print(f"file={path}")
print(f"duration={dur:.1f}s samples={len(x)} rms={rms:.4f} peak={peak:.3f} "
      f"clip%={clip*100:.2f} silence%={silence*100:.1f} dBFS_rms={20*np.log10(rms+1e-9):.1f}")

import diarize, stream_asr  # noqa: E402

# offline (the accurate path; uses the diarize model's ASR + punc)
print("\n--- OFFLINE seaco-paraformer (diarization pipeline) ---")
segs = diarize.diarize(x, sr, preset_spk_num=int(sys.argv[2]) if len(sys.argv) > 2 else None, dev="cuda")
for s in segs:
    print(f"  [{s.get('spk')}] {s['text']}")
print("  OFFLINE full:", "".join(s["text"] for s in segs))

# streaming (what live captions use)
print("\n--- STREAMING paraformer-zh-streaming (live captions) ---")
cache = {}
out = []
for i in range(0, len(x), stream_asr.CHUNK):
    chunk = x[i:i+stream_asr.CHUNK]
    if len(chunk) < stream_asr.CHUNK:
        chunk = np.pad(chunk, (0, stream_asr.CHUNK - len(chunk)))
    t = stream_asr.transcribe_chunk(chunk, cache, is_final=(i+stream_asr.CHUNK >= len(x)), dev="cuda")
    if t:
        out.append(t)
print("  STREAMING full:", "".join(out))
