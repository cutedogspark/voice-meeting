"""A Meeting = one or more audio Tracks (per-device mics and/or a room mic).

Multi-device: each participant joins with their own mic -> a "device" track whose
speaker is always that participant (known, accurate). Single-mic (the original
mode): a "room" track that voiceprint-diarization splits into Speaker 1/2/3.
A meeting may mix both. merged() combines every track's segments onto one
meeting-wide timeline (aligned by each track's first-audio wall clock).
"""
import json
import re
import time
from pathlib import Path

from session import Session as Track

# Whitelist for meeting_id / track ids that become on-disk directory names.
# Both come straight from client query params, so they MUST be constrained to a
# safe charset (no ".", "/", "\" etc.) to prevent path traversal — the front-end
# genId() only ever produces [A-Za-z0-9_-]. Mirrors the resolve() guard already
# in the DELETE handler; this stops a bad id from creating a dir in the first place.
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def valid_id(s) -> bool:
    """True iff s is a safe id (1-64 chars of [A-Za-z0-9_-]). Never raises."""
    return isinstance(s, str) and _ID_RE.fullmatch(s) is not None


def should_evict(idle_s: float, is_live: bool, ttl_s: float) -> bool:
    """Auto-cleanup decision for a meeting (memory eviction only; disk is kept).

    SAFETY: a live meeting is NEVER evicted; ttl_s <= 0 disables cleanup. Only a
    meeting idle (no audio) for LONGER than the TTL and not currently live is
    eligible — recent, still-viewable ended meetings stay until they age out."""
    if ttl_s <= 0 or is_live:
        return False
    return idle_s > ttl_s


class Meeting:
    def __init__(self, meeting_id: str, root: Path, title: str = "", sr: int = 16000):
        self.id = meeting_id
        self.sr = sr
        self.root = root / meeting_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "meeting.json"   # meeting-level title/created
        self.title = title or meeting_id
        self.created = time.time()
        # restore persisted meeting meta (title/created) so the lobby keeps the
        # real name + order after a backend restart, not just the random id.
        if self.meta_path.exists():
            try:
                mm = json.loads(self.meta_path.read_text())
                self.title = title or mm.get("title", self.title)
                self.created = mm.get("created", self.created)
            except Exception:  # noqa: BLE001
                pass
        self.tracks: dict[str, Track] = {}
        # resume: load any existing tracks on disk (dirs only; meeting.json is a file)
        if self.root.exists():
            for d in sorted(self.root.iterdir()):
                if d.is_dir():
                    self.tracks[d.name] = Track(d.name, self.root, sr)
        self.save_meta()

    def save_meta(self):
        try:
            self.meta_path.write_text(json.dumps(
                {"title": self.title, "created": self.created}, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            pass

    def started_at(self) -> float:
        """Reliable meeting time for the lobby (date+time).

        For a genuinely new meeting, meeting.json `created` (the lobby-join time)
        is correct. For a LEGACY meeting whose `created` was overwritten by the
        persistence restart, fall back to the earliest audio.pcm write time (the
        actual recording). min() picks the right one in both cases: a new
        meeting's created precedes its first audio; a legacy meeting's audio
        predates its overwritten created. No-audio (standby) meetings keep created.
        """
        earliest = None
        for t in self.tracks.values():
            try:
                if t.audio_path.exists():
                    mt = t.audio_path.stat().st_mtime
                    if earliest is None or mt < earliest:
                        earliest = mt
            except Exception:  # noqa: BLE001
                pass
        return self.created if earliest is None else min(self.created, earliest)

    def is_live(self, now: float, window: float) -> bool:
        """True iff a track is actively RECORDING right now: active + has real
        audio + an audio frame within `window` seconds. A standby join (no audio)
        or a paused/old/ended track does not count. Single source of truth for
        the lobby's 進行中 badge AND the auto-cleanup safety check."""
        return any(t.status == "active" and t.has_audio()
                   and (now - t.updated) <= window for t in self.tracks.values())

    def last_activity(self) -> float:
        """Most recent track update (last audio frame / transcript). Falls back
        to the meeting's created time when there are no tracks yet."""
        ups = [t.updated for t in self.tracks.values()]
        return max(ups) if ups else self.created

    def get_track(self, track_id: str, name: str = "", mode: str = "room") -> Track:
        if not valid_id(track_id):
            raise ValueError(f"invalid track id: {track_id!r}")
        t = self.tracks.get(track_id)
        if t is None:
            t = Track(track_id, self.root, self.sr, name=name, mode=mode)
            self.tracks[track_id] = t
        elif name and t.name != name:
            t.name = name
            t._save_meta()
        return t

    def participants(self) -> list[dict]:
        # Only tracks that actually recorded audio count as participants/speakers.
        # Standby joins (connected, never pressed 開始 -> no audio.pcm) and any
        # previously-accumulated empty tracks are excluded from the list & counts.
        return [{
            "track": tid,
            "name": t.name or ("房間麥克風" if t.mode == "room" else "講者"),
            "mode": t.mode,
        } for tid, t in self.tracks.items() if t.has_audio()]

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
