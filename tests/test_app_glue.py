"""Runtime tests for the app.py glue added in fix-round1 (no GPU/FunASR needed —
diarize/stream_asr import FunASR lazily, so app imports with just fastapi+numpy).

Verifies the orchestration around the (separately unit-tested) pure predicates:
  - H2: get_meeting / delete_meeting reject bad ids
  - H1: _evict_idle_meetings frees ONLY idle, non-live, unconnected meetings and
        KEEPS their on-disk recording (the safety guarantee for the public demo).

Run: PYTHONPATH=backend MEETING_DATA=<tmp> .venv-test/bin/python -m pytest tests/test_app_glue.py -q
"""
import asyncio
import os
import sys
import tempfile
import time

# app.ROOT is read from MEETING_DATA at import time -> point it at a temp dir.
os.environ.setdefault("MEETING_DATA", tempfile.mkdtemp(prefix="vm-app-"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import app  # noqa: E402


def _reset():
    app._meetings.clear()
    app._conns.clear()
    app._streams.clear()
    app._last_dur.clear()


def _make(mid, *, status, age_s, audio=True):
    """Create a meeting `mid` with one track, `age_s` seconds since last audio."""
    m = app.get_meeting(mid, "T")
    t = m.get_track("trk", mode="room")
    if audio:
        t.append_pcm(b"\x00\x00" * 100)
    t.status = status
    t.updated = time.time() - age_s
    return m


# ───────────────────────────── H2 validation ──────────────────────────────
def test_get_meeting_rejects_traversal_id():
    _reset()
    for bad in ["../etc", "a/b", "a.b", "", "x" * 65]:
        try:
            app.get_meeting(bad)
            assert False, f"expected ValueError for {bad!r}"
        except ValueError:
            pass


def test_get_meeting_accepts_valid_id():
    _reset()
    m = app.get_meeting("good_id-1")
    assert m.id == "good_id-1"


def test_delete_meeting_rejects_bad_id_without_touching_disk():
    _reset()
    res = asyncio.run(app.delete_meeting("../../etc"))
    assert res == {"ok": False, "deleted": None}


# ───────────────────────── H1 eviction safety ─────────────────────────────
def test_evicts_idle_non_live_but_keeps_disk(monkeypatch):
    _reset()
    monkeypatch.setattr(app, "LOBBY_WINDOW_S", 100)
    m = _make("idlemtg", status="ended", age_s=100_000)   # ended long ago
    disk = m.root
    assert disk.exists()
    app._evict_idle_meetings()
    assert "idlemtg" not in app._meetings          # freed from memory
    assert disk.exists()                            # SAFETY: recording kept on disk


def test_never_evicts_live_meeting(monkeypatch):
    _reset()
    monkeypatch.setattr(app, "LOBBY_WINDOW_S", 100)
    _make("livemtg", status="active", age_s=1)      # recording right now
    # force the idle math to "old" anyway — is_live must still protect it
    app._meetings["livemtg"].tracks["trk"].updated = time.time() - 100_000
    # (now it's NOT live because updated is old) -> make it genuinely live again:
    app._meetings["livemtg"].tracks["trk"].updated = time.time() - 1
    app._evict_idle_meetings()
    assert "livemtg" in app._meetings               # live -> never evicted


def test_keeps_recent_viewable_meeting(monkeypatch):
    _reset()
    monkeypatch.setattr(app, "LOBBY_WINDOW_S", 100)
    _make("recentmtg", status="ended", age_s=30)    # ended 30s ago, within TTL
    app._evict_idle_meetings()
    assert "recentmtg" in app._meetings             # still viewable -> kept


def test_never_evicts_connected_meeting(monkeypatch):
    _reset()
    monkeypatch.setattr(app, "LOBBY_WINDOW_S", 100)
    _make("connmtg", status="ended", age_s=100_000)
    app._conns["connmtg"] = {object()}              # someone is connected (viewer)
    app._evict_idle_meetings()
    assert "connmtg" in app._meetings               # connected -> never evicted


def test_eviction_clears_stream_bookkeeping(monkeypatch):
    _reset()
    monkeypatch.setattr(app, "LOBBY_WINDOW_S", 100)
    _make("bk", status="ended", age_s=100_000)
    app._streams[("bk", "trk")] = {"buf": None, "since": 0}
    app._last_dur[("bk", "trk")] = 1.0
    app._evict_idle_meetings()
    assert not any(k[0] == "bk" for k in app._streams)
    assert not any(k[0] == "bk" for k in app._last_dur)


def test_eviction_disabled_when_ttl_zero(monkeypatch):
    _reset()
    monkeypatch.setattr(app, "LOBBY_WINDOW_S", 0)
    _make("nevermtg", status="ended", age_s=10**9)
    app._evict_idle_meetings()
    assert "nevermtg" in app._meetings               # ttl<=0 disables cleanup
