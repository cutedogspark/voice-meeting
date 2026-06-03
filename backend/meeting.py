"""A Meeting = one or more audio Tracks (per-device mics and/or a room mic).

Multi-device: each participant joins with their own mic -> a "device" track whose
speaker is always that participant (known, accurate). Single-mic (the original
mode): a "room" track that voiceprint-diarization splits into Speaker 1/2/3.
A meeting may mix both. merged() combines every track's segments onto one
meeting-wide timeline (aligned by each track's first-audio wall clock).
"""
import time
from pathlib import Path

from session import Session as Track


class Meeting:
    def __init__(self, meeting_id: str, root: Path, title: str = "", sr: int = 16000):
        self.id = meeting_id
        self.sr = sr
        self.root = root / meeting_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.title = title or meeting_id
        self.created = time.time()
        self.tracks: dict[str, Track] = {}
        # resume: load any existing tracks on disk
        if self.root.exists():
            for d in sorted(self.root.iterdir()):
                if d.is_dir():
                    self.tracks[d.name] = Track(d.name, self.root, sr)

    def get_track(self, track_id: str, name: str = "", mode: str = "room") -> Track:
        t = self.tracks.get(track_id)
        if t is None:
            t = Track(track_id, self.root, self.sr, name=name, mode=mode)
            self.tracks[track_id] = t
        elif name and t.name != name:
            t.name = name
            t._save_meta()
        return t

    def participants(self) -> list[dict]:
        return [{
            "track": tid,
            "name": t.name or ("房間麥克風" if t.mode == "room" else "講者"),
            "mode": t.mode,
        } for tid, t in self.tracks.items()]

    def merged(self) -> dict:
        t0s = [t.t0 for t in self.tracks.values() if t.t0]
        m0 = min(t0s) if t0s else time.time()
        segs = []
        for tid, t in self.tracks.items():
            off = (t.t0 - m0) if t.t0 else 0.0
            tsegs = t.display_segments()        # C.4 smoothed view (raw kept intact)
            disp = None
            if t.mode == "room":
                first = {}
                for s in tsegs:
                    first.setdefault(s["speaker"], s["start"])
                order = sorted(first, key=lambda p: first[p])
                disp = {p: i + 1 for i, p in enumerate(order)}
            for s in tsegs:
                segs.append({
                    "start": round(off + s["start"], 3),
                    "label": t.label(s["speaker"], disp),
                    "text": s["text"],
                    "key": f"{tid}:{s['speaker']}" if t.mode == "room" else tid,
                })
        segs.sort(key=lambda x: x["start"])
        return {
            "type": "transcript",
            "meeting_id": self.id,
            "title": self.title,
            "participants": self.participants(),
            "segments": segs,
        }
