"""Meeting session: persistent state + stable speaker ids + naming.

One Session per meeting_id. Audio is appended to an on-disk PCM file (so a
reconnecting client — or a restarted server — can resume), and metadata
(speaker names, status) to a JSON sidecar.

Speaker-id STABILITY across the periodic full re-diarization runs is done by
**time-overlap stitching**: because we always re-diarize the whole accumulated
audio, each run's run-local clusters are matched back to persistent speaker ids
by how much their segments overlap the previously-accepted speakers in time.
This keeps "Speaker 1" = the same person run-to-run without needing raw
embeddings, and is robust to FunASR renumbering clusters between runs.
"""
import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

try:
    import opencc
    _s2twp = opencc.OpenCC("s2twp")
except Exception:  # noqa: BLE001
    _s2twp = None

log = logging.getLogger("meeting.session")

# ---- C.4 display-layer diarization smoothing (tunable, conservative) --------
# These NEVER mutate the raw segments; they only shape the per-track view sent
# to clients. Defaults are deliberately conservative: we'd rather under-merge
# than swallow a genuine fast speaker change. All overridable via env.
SMOOTH_ON          = os.environ.get("DIAR_SMOOTH", "1") != "0"
MIN_SEG_S          = float(os.environ.get("DIAR_MIN_SEG_S", "0.15"))   # drop blips shorter than this (noise/filler)
MERGE_GAP_S        = float(os.environ.get("DIAR_MERGE_GAP_S", "0.6"))  # merge same-speaker segments if the gap <= this
INTERJ_MAX_S       = float(os.environ.get("DIAR_INTERJ_MAX_S", "0.6")) # an "interjection" is a segment no longer than this
INTERJ_FLANK_MIN_S = float(os.environ.get("DIAR_INTERJ_FLANK_S", "1.2")) # both neighbours must be at least this long
INTERJ_GAP_S       = float(os.environ.get("DIAR_INTERJ_GAP_S", "0.8"))  # interjection within this gap of BOTH neighbours


def _smooth_segments(segs: list[dict]) -> list[dict]:
    """Display-only smoothing of one track's segments (operates on a COPY).

    Order matters:
      (b) interjection re-attach: a short segment flanked on BOTH sides by the
          SAME *other* speaker (both neighbours long + time-near) is treated as
          that speaker — fixes single-word turns like 「拿去」 stolen by a wrong
          cluster. Requires identical flanking speaker, so genuine A-B-C swaps
          are never merged.
      (c) drop ultra-short blips (< MIN_SEG_S) — likely noise/語助詞 (no audio
          energy at this layer, so length is the only signal; kept tiny).
      (a) merge adjacent SAME-speaker segments within MERGE_GAP_S — de-fragments
          choppy output.
    """
    if not segs:
        return segs
    s = [dict(x) for x in sorted(segs, key=lambda x: (x["start"], x["speaker"]))]

    # (b) interjection re-attach
    for i in range(1, len(s) - 1):
        cur, pv, nx = s[i], s[i - 1], s[i + 1]
        if (cur["end"] - cur["start"]) <= INTERJ_MAX_S \
           and pv["speaker"] == nx["speaker"] and cur["speaker"] != pv["speaker"] \
           and (pv["end"] - pv["start"]) >= INTERJ_FLANK_MIN_S \
           and (nx["end"] - nx["start"]) >= INTERJ_FLANK_MIN_S \
           and (cur["start"] - pv["end"]) <= INTERJ_GAP_S \
           and (nx["start"] - cur["end"]) <= INTERJ_GAP_S:
            cur["speaker"] = pv["speaker"]

    # (c) drop ultra-short blips
    s = [x for x in s if (x["end"] - x["start"]) >= MIN_SEG_S]
    if not s:
        return s

    # (a) merge adjacent same-speaker within gap
    out = [s[0]]
    for x in s[1:]:
        last = out[-1]
        if x["speaker"] == last["speaker"] and (x["start"] - last["end"]) <= MERGE_GAP_S:
            last["text"] = (last["text"] + x["text"]).strip()
            last["end"] = x["end"]
        else:
            out.append(x)
    return out


# ---- H1 防爆: per-track recording cap ---------------------------------------
# A single runaway / abandoned tab (or a malicious client) could otherwise stream
# 16k PCM forever and fill the disk. Cap the per-track audio length; once reached,
# further frames are dropped (append_pcm is a no-op). Generous default (6h) so it
# never bites a real meeting; set MEETING_MAX_TRACK_S=0 to disable the cap.
MAX_TRACK_S = float(os.environ.get("MEETING_MAX_TRACK_S", "21600"))   # 6 hours


def over_capacity(num_bytes: int, sr: int, max_seconds: float) -> bool:
    """True iff `num_bytes` of 16-bit mono PCM @ sr already meets/exceeds the cap.
    max_seconds <= 0 disables the cap (always False)."""
    if max_seconds <= 0:
        return False
    return (num_bytes / 2 / sr) >= max_seconds


def _to_traditional(text: str) -> str:
    if _s2twp and text:
        try:
            return _s2twp.convert(text)
        except Exception:  # noqa: BLE001
            return text
    return text


def _overlap(a: list[tuple], b: list[tuple]) -> float:
    """Total overlapping seconds between two lists of (start,end) intervals."""
    tot = 0.0
    for s1, e1 in a:
        for s2, e2 in b:
            tot += max(0.0, min(e1, e2) - max(s1, s2))
    return tot


class Session:
    """One audio TRACK. A meeting has one or more of these:
      - mode="device": one participant's own mic -> speaker is always `name`
        (known, no voiceprint guessing; diarize with preset_spk_num=1).
      - mode="room": a shared room mic -> voiceprint diarization splits speakers.
    (Kept the name `Session` for back-compat; conceptually it's a Track.)
    """
    def __init__(self, track_id: str, root: Path, sr: int = 16000,
                 name: str = "", mode: str = "room"):
        self.id = track_id
        self.sr = sr
        self.dir = root / track_id
        # NOTE: the dir is created lazily on the FIRST real audio (append_pcm),
        # not here. Merely joining/connecting a track (standby) must leave no
        # on-disk footprint, so silent joins don't accumulate empty tracks that
        # inflate the speaker/participant count.
        self.audio_path = self.dir / "audio.pcm"   # raw int16 LE mono @ sr
        self.meta_path = self.dir / "meta.json"
        self.lock = threading.Lock()
        self.status = "active"
        self.created = time.time()
        self.updated = self.created
        self.t0: float | None = None               # wall time of first audio (timeline align)
        self.name = name                           # participant name (device mode)
        self.mode = mode                           # "device" | "room"
        self.names: dict[int, str] = {}            # persistent speaker id -> name (room mode)
        self.segments: list[dict] = []             # accepted: {speaker,text,start,end}
        self.preset_spk_num: int | None = (1 if mode == "device" else None)
        self.device: str = "cuda"                  # compute device for FunASR (cuda/cpu)
        self._next_pid = 0
        self._load_meta()

    def label(self, pid: int, disp: dict | None = None) -> str:
        """Display label for a speaker id. device mode -> participant name;
        room mode -> custom name or compact 'Speaker N'."""
        if self.mode == "device":
            return self.name or "講者"
        if pid in self.names:
            return self.names[pid]
        return f"Speaker {disp.get(pid, pid + 1)}" if disp else f"Speaker {pid + 1}"

    # ---- persistence ----
    def _load_meta(self):
        if self.meta_path.exists():
            try:
                m = json.loads(self.meta_path.read_text())
                self.names = {int(k): v for k, v in m.get("names", {}).items()}
                self.status = m.get("status", "active")
                self.created = m.get("created", self.created)
                self.updated = m.get("updated", self.created)   # real last-audio time (for live detection after restart)
                self._next_pid = m.get("next_pid", 0)
                self.preset_spk_num = m.get("preset_spk_num", self.preset_spk_num)
                self.device = m.get("device", "cuda")
                self.name = m.get("name", self.name)
                self.mode = m.get("mode", self.mode)
                self.t0 = m.get("t0", None)
                # persisted transcript -> viewable after a backend restart with
                # no re-diarization needed (raw stitched segments).
                self.segments = m.get("segments", [])
            except Exception:  # noqa: BLE001
                log.warning("meta load failed for %s", self.id)

    def has_audio(self) -> bool:
        """True only once this track has recorded real audio. A standby join
        (connected but never pressed 開始) has no audio.pcm, so it is NOT a real
        speaker and must be excluded from participant lists and counts."""
        try:
            return self.audio_path.exists() and self.audio_path.stat().st_size > 0
        except Exception:  # noqa: BLE001
            return False

    def _save_meta(self):
        # A track is persisted only once it has real audio. Standby joins
        # (set_device/set_speakers/rename before any recording) update in-memory
        # state only — no dir/meta is written, so they neither hit disk nor
        # accumulate. append_pcm persists on the first audio frame.
        if not self.audio_path.exists():
            return
        self.meta_path.write_text(json.dumps({
            "names": {str(k): v for k, v in self.names.items()},
            "status": self.status, "created": self.created,
            "updated": self.updated, "next_pid": self._next_pid,
            "preset_spk_num": self.preset_spk_num, "device": self.device,
            "name": self.name, "mode": self.mode, "t0": self.t0,
            "segments": self.segments,
        }, ensure_ascii=False))

    def set_speakers(self, n):
        with self.lock:
            self.preset_spk_num = int(n) if n else None
            self._save_meta()

    def effective_spk_num(self) -> int | None:
        """Speaker count to feed FunASR. Explicit `preset_spk_num` (device=1, or a
        user-chosen 人數) wins. Otherwise, once the user has NAMED >=2 speakers in a
        room track, pin the count to the number of named speakers: this stops
        FunASR auto-estimation from drifting the cluster count run-to-run, which is
        what makes named speakers revert to 'Speaker N' (see _stitch)."""
        if self.preset_spk_num and self.preset_spk_num > 0:
            return self.preset_spk_num
        if self.mode == "room":
            named = len([v for v in self.names.values() if v])
            if named >= 2:
                return named
        return None

    def set_device(self, d):
        with self.lock:
            self.device = "cpu" if str(d).lower() == "cpu" else "cuda"
            self._save_meta()

    # ---- audio ----
    def append_pcm(self, pcm_bytes: bytes):
        with self.lock:
            # 防爆: drop frames once this track hits the recording cap.
            cur = self.audio_path.stat().st_size if self.audio_path.exists() else 0
            if over_capacity(cur, self.sr, MAX_TRACK_S):
                return
            first = self.t0 is None
            if first:
                self.t0 = time.time()              # mark track start for timeline align
                self.dir.mkdir(parents=True, exist_ok=True)   # lazily materialise the track on first real audio
            with open(self.audio_path, "ab") as f:
                f.write(pcm_bytes)
            self.updated = time.time()
            if first:
                self._save_meta()                  # now a real track: persist name/mode/t0/status

    def get_audio(self) -> np.ndarray:
        if not self.audio_path.exists():
            return np.zeros(0, dtype=np.float32)
        raw = np.fromfile(self.audio_path, dtype=np.int16)
        return (raw.astype(np.float32) / 32768.0)

    def duration(self) -> float:
        if not self.audio_path.exists():
            return 0.0
        return self.audio_path.stat().st_size / 2 / self.sr

    # ---- speaker-id stitching ----
    def _stitch(self, raw: list[dict]) -> list[dict]:
        """Map this run's run-local `spk` clusters to persistent ids, keeping
        NAMED speakers sticky so they never revert to 'Speaker N'.

        Strategy:
          1. Match clusters to previously-accepted pids by max time-overlap,
             but PRIORITISE named pids (a named speaker keeps its cluster on ties
             and re-clustering wobble).
          2. After a restart (segments empty but names remembered), re-anchor
             clusters to the named pids by first-appearance order, so names are
             not lost when the in-memory transcript is rebuilt from scratch.
          3. A leftover cluster reuses a still-unused named pid before minting a
             brand-new id — combined with effective_spk_num() pinning the count,
             this keeps the same N people on the same N named ids run-to-run.
        """
        clusters: dict[int, list[tuple]] = {}
        for s in raw:
            clusters.setdefault(s["spk"], []).append((s["start"], s["end"]))
        clu_order = sorted(clusters, key=lambda c: min(st for st, _ in clusters[c]))

        prev: dict[int, list[tuple]] = {}
        for s in self.segments:
            prev.setdefault(s["speaker"], []).append((s["start"], s["end"]))

        local2pid: dict[int, int] = {}
        used_pid: set[int] = set()

        if prev:
            # (named?, overlap) desc, greedy 1:1 — named pids win on ties/wobble.
            pairs = []
            for c, civ in clusters.items():
                for p, piv in prev.items():
                    ov = _overlap(civ, piv)
                    if ov > 0:
                        pairs.append((1 if p in self.names else 0, ov, c, p))
            pairs.sort(reverse=True)
            for _named, _ov, c, p in pairs:
                if c in local2pid or p in used_pid:
                    continue
                local2pid[c] = p
                used_pid.add(p)
        elif self.names:
            # post-restart: no prior segments, but we remember names -> re-anchor.
            for c, p in zip(clu_order, sorted(self.names)):
                local2pid[c] = p
                used_pid.add(p)

        # leftover clusters: reuse an unused NAMED pid first, else a new id.
        spare_named = [p for p in sorted(self.names) if p not in used_pid]
        for c in clu_order:
            if c in local2pid:
                continue
            if spare_named:
                local2pid[c] = spare_named.pop(0)
            else:
                local2pid[c] = self._next_pid
                self._next_pid += 1
            used_pid.add(local2pid[c])
        return [{**s, "speaker": local2pid[s["spk"]]} for s in raw]

    def update_transcript(self, raw: list[dict]):
        """Accept a fresh diarization result (run-local clusters) -> stable ids."""
        with self.lock:
            stitched = self._stitch(raw)
            for s in stitched:
                s["text"] = _to_traditional(s["text"])
            stitched.sort(key=lambda x: (x["start"], x["speaker"]))
            self.segments = stitched
            self._next_pid = max(self._next_pid, *(s["speaker"] for s in stitched), -1) + 1 \
                if stitched else self._next_pid
            self.updated = time.time()
            self._save_meta()

    def rename(self, speaker_id: int, name: str):
        with self.lock:
            self.names[int(speaker_id)] = name
            self._save_meta()

    def stop(self):
        with self.lock:
            self.status = "ended"
            self._save_meta()

    # ---- client view ----
    def display_segments(self) -> list[dict]:
        """Smoothed (C.4) copy of segments for display/merge. Raw self.segments
        is never mutated. Returns raw if smoothing is disabled."""
        with self.lock:
            return _smooth_segments(self.segments) if SMOOTH_ON else [dict(s) for s in self.segments]

    def to_client(self) -> dict:
        with self.lock:
            segs = _smooth_segments(self.segments) if SMOOTH_ON else self.segments
            # internal persistent ids can be sparse (0,3,…) after stitching; show
            # compact, appearance-ordered numbers (Speaker 1,2,3) but keep the
            # persistent id as the stable key for colors + rename.
            first_seen = {}
            for s in segs:
                first_seen.setdefault(s["speaker"], s["start"])
            order = sorted(first_seen, key=lambda p: first_seen[p])
            disp = {p: i + 1 for i, p in enumerate(order)}
            label = lambda p: self.names.get(p) or f"Speaker {disp.get(p, p + 1)}"
            return {
                "type": "transcript",
                "meeting_id": self.id,
                "status": self.status,
                "duration": round(self.duration(), 1),
                "device": self.device,
                "preset_spk_num": self.preset_spk_num,
                "speakers": [{"id": p, "name": label(p)} for p in order],
                "segments": [{
                    "speaker": s["speaker"], "name": label(s["speaker"]),
                    "text": s["text"], "start": s["start"], "end": s["end"],
                } for s in segs],
            }
