"""Room-mode regression test: one shared mic, voiceprint diarization splits
speakers. Verifies the original single-mic path still works under the
multi-track backend (segment key = 'track:spk', label 'Speaker N')."""
import asyncio
import json
import os
import sys

import numpy as np
import websockets

BASE = f"ws://{os.environ.get('MEETING_BACKEND', '127.0.0.1:8014')}/ws/meeting"
CHUNK = 8000


async def main():
    pcm = np.fromfile(sys.argv[1], dtype=np.int16)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None  # preset speaker count
    mid, track = "e2eroom1", "room"
    transcripts = []
    url = f"{BASE}?id={mid}&track={track}&name=&mode=room&device=cuda&title=房間麥克風測試"
    async with websockets.connect(url, max_size=16 * 2**20) as ws:
        async def reader():
            try:
                async for m in ws:
                    d = json.loads(m)
                    if d.get("type") == "transcript":
                        transcripts.append(d)
            except Exception:
                pass
        rt = asyncio.create_task(reader())
        if n:
            await ws.send(json.dumps({"type": "set_speakers", "track": track, "n": n}))
        for i in range(0, len(pcm), CHUNK):
            await ws.send(pcm[i:i + CHUNK].tobytes())
            await asyncio.sleep(0.12)
        await asyncio.sleep(10)
        await ws.send(json.dumps({"type": "finalize", "track": track}))
        await asyncio.sleep(6)
        rt.cancel()
    final = transcripts[-1] if transcripts else {}
    labels = set()
    for s in final.get("segments", []):
        labels.add(s["label"])
        print(f"  +{s['start']:6.2f}s [{s['label']}] ({s['key']}) {s['text'][:45]}")
    print("distinct speaker labels:", labels)
    print("RESULT:", "PASS" if len(labels) >= 2 and all(":" in s["key"] for s in final.get("segments", [])) else "FAIL")


asyncio.run(main())
