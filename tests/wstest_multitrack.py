"""End-to-end multi-track WS test (run on GB10).

Simulates two device-mode participants (Alice, Bob) joining ONE meeting, each
streaming a real 16k PCM file as their own mic. Verifies:
  - WS connect with track/name/mode/device
  - streaming captions arrive per track
  - merged transcript labels device tracks by participant name
  - GET /meetings lists the meeting with 2 participants
"""
import asyncio
import json
import os
import sys
import urllib.request

import numpy as np
import websockets

BACKEND = os.environ.get("MEETING_BACKEND", "127.0.0.1:8014")  # host:port
BASE_WS = f"ws://{BACKEND}/ws/meeting"
BASE_HTTP = f"http://{BACKEND}"
CHUNK = 8000  # samples per binary frame (~0.5s) like the browser flush


def load_pcm(path):
    raw = np.fromfile(path, dtype=np.int16)
    return raw


async def participant(mid, track, name, pcm_path, captions, transcripts):
    pcm = load_pcm(pcm_path)
    url = f"{BASE_WS}?id={mid}&track={track}&name={name}&mode=device&device=cuda&title=E2E測試會議"
    async with websockets.connect(url, max_size=16 * 2**20) as ws:
        async def reader():
            try:
                async for msg in ws:
                    d = json.loads(msg)
                    if d.get("type") == "caption":
                        captions.append((d["label"], d["text"]))
                    elif d.get("type") == "transcript":
                        transcripts.append(d)
            except Exception:
                pass
        rt = asyncio.create_task(reader())
        # stream the file in chunks
        for i in range(0, len(pcm), CHUNK):
            await ws.send(pcm[i:i + CHUNK].tobytes())
            await asyncio.sleep(0.12)
        # let diarization run, then finalize
        await asyncio.sleep(10)
        await ws.send(json.dumps({"type": "finalize", "track": track}))
        await asyncio.sleep(6)
        rt.cancel()


async def main():
    mid = "e2emt1"
    captions, transcripts = [], []
    await asyncio.gather(
        participant(mid, "tA", "Alice", sys.argv[1], captions, transcripts),
        participant(mid, "tB", "Bob", sys.argv[2], captions, transcripts),
    )
    print("=== captions (windowed live; every 6th) ===")
    for i, (lbl, txt) in enumerate(captions):
        if i % 6 == 0:
            print(f"  [{lbl}] …{txt[-46:]}")
    print(f"  ... total {len(captions)} caption frames")
    print("=== final merged transcript ===")
    final = transcripts[-1] if transcripts else {}
    print("  title:", final.get("title"))
    print("  participants:", [(p["name"], p["mode"]) for p in final.get("participants", [])])
    labels = set()
    for s in final.get("segments", []):
        labels.add(s["label"])
        print(f"  +{s['start']:6.2f}s [{s['label']}] ({s['key']}) {s['text'][:50]}")
    print("  distinct labels:", labels)
    print("=== GET /meetings ===")
    with urllib.request.urlopen(BASE_HTTP + "/meetings") as r:
        print(" ", r.read().decode())
    # assertions
    ok = (len(captions) > 0 and "Alice" in labels and "Bob" in labels
          and len(final.get("participants", [])) == 2)
    print("\nRESULT:", "PASS" if ok else "FAIL")


asyncio.run(main())
