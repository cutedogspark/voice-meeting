"""Pure-logic unit tests (no GPU / no FunASR / no network).

Covers the two hardening fixes added in fix-round1:
  - H2 path-traversal: valid_id() id whitelist
  - H1 auto-cleanup:  Meeting.is_live / last_activity, should_evict predicate,
                      and the per-track capacity cap (over_capacity / append_pcm)
plus a regression net around the trickiest existing logic (session._stitch),
which has been repeatedly patched and had no test before.

Run:  PYTHONPATH=backend .venv-test/bin/python -m pytest tests/test_unit.py -q
Only numpy is required (opencc is optional in session.py).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import meeting as meeting_mod          # noqa: E402
import session as session_mod          # noqa: E402
from meeting import Meeting, valid_id, should_evict   # noqa: E402
from session import Session as Track   # noqa: E402


# ───────────────────────── H2: valid_id whitelist ─────────────────────────
def test_valid_id_accepts_generated_ids():
    # the front-end genId() produces exactly these shapes
    assert valid_id("mlq1z2_abcd")
    assert valid_id("t9f8e7-XYZ")
    assert valid_id("a")
    assert valid_id("A1_-z9")
    assert valid_id("x" * 64)            # boundary: 64 chars allowed


def test_valid_id_rejects_path_traversal_and_junk():
    assert not valid_id("../etc")
    assert not valid_id("..")
    assert not valid_id("a/b")
    assert not valid_id("a\\b")
    assert not valid_id("a.b")           # dots are not allowed (no path tricks)
    assert not valid_id("")              # empty
    assert not valid_id("x" * 65)        # boundary: 65 chars rejected
    assert not valid_id("你好")          # non-ascii
    assert not valid_id("a b")           # whitespace
    assert not valid_id("a\x00b")        # NUL
    assert not valid_id(None)            # wrong type must not explode


# ───────────────────────── H1: should_evict predicate ─────────────────────
def test_should_evict_removes_stale_non_live():
    # idle far beyond TTL, not live -> evict (memory only; caller keeps disk)
    assert should_evict(idle_s=100_000, is_live=False, ttl_s=86_400) is True


def test_should_evict_never_touches_live_meeting():
    # SAFETY: a live meeting is NEVER evicted, even if idle math says otherwise.
    assert should_evict(idle_s=100_000, is_live=True, ttl_s=86_400) is False


def test_should_evict_keeps_recent_viewable_meeting():
    # SAFETY: an ended-but-recent (viewable) meeting within TTL is kept.
    assert should_evict(idle_s=300, is_live=False, ttl_s=86_400) is False


def test_should_evict_disabled_when_ttl_non_positive():
    # TTL <= 0 disables auto-cleanup entirely (env "set very high / 0 to disable").
    assert should_evict(idle_s=10**9, is_live=False, ttl_s=0) is False
    assert should_evict(idle_s=10**9, is_live=False, ttl_s=-1) is False


# ───────────────────── H1: Meeting.is_live / last_activity ─────────────────
def _track(m: Meeting, tid: str, status: str, updated: float, audio: bool = True) -> Track:
    t = m.get_track(tid, mode="room")
    if audio:
        t.append_pcm(b"\x00\x00" * 100)   # materialise audio.pcm (has_audio True)
    t.status = status
    t.updated = updated
    return t


def test_meeting_is_live_true_only_for_active_recent_audio(tmp_path):
    m = Meeting("mlive", tmp_path, "T")
    now = 1_000_000.0
    _track(m, "t1", "active", updated=now - 2)        # recording right now
    assert m.is_live(now, window=10) is True


def test_meeting_is_live_false_when_paused_or_old(tmp_path):
    m = Meeting("mold", tmp_path, "T")
    now = 1_000_000.0
    _track(m, "t1", "active", updated=now - 60)       # last frame 60s ago > window
    assert m.is_live(now, window=10) is False


def test_meeting_is_live_false_for_ended_track(tmp_path):
    m = Meeting("mended", tmp_path, "T")
    now = 1_000_000.0
    _track(m, "t1", "ended", updated=now - 1)         # ended, viewable, not live
    assert m.is_live(now, window=10) is False


def test_meeting_is_live_false_for_standby_without_audio(tmp_path):
    m = Meeting("mstandby", tmp_path, "T")
    now = 1_000_000.0
    _track(m, "t1", "active", updated=now, audio=False)   # joined, never recorded
    assert m.is_live(now, window=10) is False


def test_meeting_is_live_uses_freshest_track(tmp_path):
    # one stale track must not hide a second, currently-live track.
    m = Meeting("mmix", tmp_path, "T")
    now = 1_000_000.0
    _track(m, "t1", "active", updated=now - 9999)
    _track(m, "t2", "active", updated=now - 1)
    assert m.is_live(now, window=10) is True


def test_last_activity_is_most_recent_track_update(tmp_path):
    m = Meeting("macts", tmp_path, "T")
    now = 1_000_000.0
    _track(m, "t1", "ended", updated=now - 5000)
    _track(m, "t2", "ended", updated=now - 50)
    assert m.last_activity() == now - 50


def test_last_activity_falls_back_to_created_when_no_tracks(tmp_path):
    m = Meeting("mempty", tmp_path, "T")
    # no tracks -> never crashes; uses meeting created time
    assert m.last_activity() == m.created


# ───────────────── H1: per-track capacity cap (防爆) ───────────────────────
def test_over_capacity_pure_boundary():
    sr = 16000
    # 10s at 16k mono int16 = 16000*10*2 = 320000 bytes
    assert session_mod.over_capacity(320_000, sr, 10) is True
    assert session_mod.over_capacity(319_998, sr, 10) is False
    assert session_mod.over_capacity(10**12, sr, 0) is False   # 0 disables the cap


def test_append_pcm_stops_growing_past_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(session_mod, "MAX_TRACK_S", 1.0)       # 1s cap = 32000 bytes
    t = Track("tcap", tmp_path, mode="room")
    frame = (b"\x01\x00") * 16000                              # 1.0s per frame
    t.append_pcm(frame)
    first = t.audio_path.stat().st_size
    t.append_pcm(frame)                                        # would exceed cap
    after = t.audio_path.stat().st_size
    assert first == 32000
    assert after == first                                       # capped, no growth


# ─────────────── regression net: session._stitch stable ids ───────────────
def _seg(spk, text, start, end):
    return {"spk": spk, "text": text, "start": start, "end": end}


def test_stitch_assigns_ids_by_first_appearance():
    t = Track("ts1", _tmp(), mode="room")
    raw = [_seg(1, "b", 5, 6), _seg(0, "a", 0, 1)]   # cluster 1 appears later in time
    out = t._stitch(raw)
    by_text = {s["text"]: s["speaker"] for s in out}
    assert by_text["a"] == 0      # earliest-starting cluster -> pid 0
    assert by_text["b"] == 1


def test_stitch_keeps_named_speaker_sticky():
    t = Track("ts2", _tmp(), mode="room")
    # prior accepted state: pid 0 spoke [0,5] and is NAMED "Gary"
    t.segments = [{"speaker": 0, "text": "x", "start": 0.0, "end": 5.0}]
    t.names = {0: "Gary"}
    t._next_pid = 1
    # new run: local cluster 7 overlaps Gary's time, local cluster 3 is new
    raw = [_seg(7, "more gary", 0.5, 4.5), _seg(3, "new person", 6.0, 8.0)]
    out = t._stitch(raw)
    m = {s["text"]: s["speaker"] for s in out}
    assert m["more gary"] == 0          # overlap -> stays Gary's pid (sticky)
    assert m["new person"] != 0         # genuinely new -> different pid


def test_stitch_reanchors_named_speakers_after_restart():
    # post-restart: in-memory segments empty, but names were persisted.
    t = Track("ts3", _tmp(), mode="room")
    t.segments = []
    t.names = {0: "Gary", 1: "Bob"}
    t._next_pid = 2
    raw = [_seg(5, "first", 0.0, 2.0), _seg(9, "second", 3.0, 5.0)]
    out = t._stitch(raw)
    m = {s["text"]: s["speaker"] for s in out}
    assert m["first"] == 0       # re-anchored to named pids by appearance order
    assert m["second"] == 1


# helper: a throwaway tmp dir for Track-only tests that don't need a Meeting
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

_TMP = Path(tempfile.mkdtemp(prefix="vm-stitch-"))


def _tmp() -> Path:
    return _TMP
