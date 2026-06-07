"""Real-time multi-track meeting backend (FastAPI + WebSocket).

A meeting has one or more tracks:
  - "device" track: a participant's own mic (speaker = their name; accurate).
  - "room" track: a shared mic (voiceprint diarization splits speakers).
Clients connect WS ?id=<meeting>&track=<track>&name=<name>&mode=<device|room>
(omit track to join as a viewer). Audio (16k int16 PCM, binary frames) goes to
that track; a streaming ASR emits live captions; a background worker re-diarizes
each track and broadcasts the merged, timeline-aligned transcript to everyone in
the meeting. LLM summary + TTS are done by the front-end via /api/* (LiteLLM).
"""
import asyncio
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

import diarize
import stream_asr
import templates
from session import _to_traditional
from meeting import Meeting, valid_id, should_evict

try:
    import torch
    torch.set_num_threads(8)
except Exception:  # noqa: BLE001
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("meeting")

ROOT = Path(os.environ.get("MEETING_DATA", "data"))
ROOT.mkdir(parents=True, exist_ok=True)
SR = 16000
DIARIZE_EVERY = float(os.environ.get("DIARIZE_EVERY", "6"))
MIN_AUDIO_S = 1.0
# A meeting is "live" (someone recording right now) if a track is active, has
# recorded audio, AND received an audio frame within this window. Recording
# appends frames every ~250ms (t.updated), so a paused/left track falls out of
# the window within seconds; a WS that merely connected in standby never had
# audio so it never counts as live.
LIVE_WINDOW_S = float(os.environ.get("MEETING_LIVE_WINDOW_S", "10"))
# Auto-cleanup TTL (was exposed in .env / start-meeting.sh but never wired up):
# a meeting idle (no audio) for longer than this AND not live is evicted from
# memory so it leaves the lobby and frees RAM. On-disk recordings are KEPT (a
# restart re-loads them); only the manual 清理/DELETE ever deletes from disk.
# Default 1 day; set 0 to disable. Eviction NEVER touches a live or connected mtg.
LOBBY_WINDOW_S = float(os.environ.get("LOBBY_WINDOW_S", "86400"))

app = FastAPI(title="voice-meeting backend (multi-track)")

_meetings: dict[str, Meeting] = {}
_conns: dict[str, set[WebSocket]] = {}
_streams: dict[tuple, dict] = {}          # (mid,track) -> {cache,buf,live}
_last_dur: dict[tuple, float] = {}


def get_meeting(mid: str, title: str = "") -> Meeting:
    if not valid_id(mid):                 # defense-in-depth (WS already validates)
        raise ValueError(f"invalid meeting id: {mid!r}")
    m = _meetings.get(mid)
    if m is None:
        m = Meeting(mid, ROOT, title)
        _meetings[mid] = m
    elif title and m.title == m.id:
        m.title = title
        m.save_meta()
    return m


def _resume_meetings():
    """On startup, repopulate the lobby from MEETING_DATA so meetings survive a
    backend restart. Resumed meetings can't be live (their WS clients are gone),
    so their tracks are marked 'ended' — viewable (transcript persisted) but not
    re-recorded. A meeting is only ever removed by the manual 清理 (DELETE)."""
    if not ROOT.exists():
        return
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name in _meetings:
            continue
        try:
            m = Meeting(d.name, ROOT)
            if not m.tracks:          # skip empty/garbage dirs
                continue
            for t in m.tracks.values():
                if t.status == "active":
                    t.status = "ended"
                    t._save_meta()
            _meetings[d.name] = m
        except Exception as e:  # noqa: BLE001
            log.warning("resume meeting %s failed: %s", d.name, e)
    log.info("resumed %d meeting(s) from %s", len(_meetings), ROOT)


def _stream(mid: str, track: str) -> dict:
    # buf = rolling tail (last WINDOW_S seconds) for live-caption decode;
    # since = samples of new audio accumulated since the last caption decode.
    return _streams.setdefault((mid, track), {"buf": np.zeros(0, np.float32), "since": 0})


async def broadcast(mid: str):
    m = _meetings.get(mid)
    if not m:
        return
    payload = m.merged()
    for ws in list(_conns.get(mid, ())):
        try:
            await ws.send_json(payload)
        except Exception:  # noqa: BLE001
            _conns[mid].discard(ws)


async def broadcast_msg(mid: str, payload: dict):
    for ws in list(_conns.get(mid, ())):
        try:
            await ws.send_json(payload)
        except Exception:  # noqa: BLE001
            _conns[mid].discard(ws)


async def diarization_worker():
    loop = asyncio.get_running_loop()
    while True:
        t0 = loop.time()
        for mid, m in list(_meetings.items()):
            changed = False
            for tid, t in list(m.tracks.items()):
                if t.status != "active":
                    continue
                dur = t.duration()
                if dur < MIN_AUDIO_S or dur == _last_dur.get((mid, tid)):
                    continue
                try:
                    audio = t.get_audio()
                    segs = await loop.run_in_executor(
                        None, diarize.diarize, audio, SR, t.effective_spk_num(), t.device)
                    if segs:
                        t.update_transcript(segs)
                        _last_dur[(mid, tid)] = dur
                        changed = True
                except Exception as e:  # noqa: BLE001
                    log.warning("diarize %s/%s failed: %s", mid, tid, e)
            if changed:
                await broadcast(mid)
        _evict_idle_meetings()
        await asyncio.sleep(max(1.0, DIARIZE_EVERY - (loop.time() - t0)))


def _evict_idle_meetings():
    """Free memory for meetings idle past LOBBY_WINDOW_S. SAFETY (public demo):
    a meeting is evicted ONLY if it is (a) not live, (b) has nobody connected
    right now, and (c) idle longer than the TTL. Eviction is memory-only — the
    on-disk recording is KEPT, so nothing viewable is destroyed (a restart
    re-loads it); the manual 清理/DELETE remains the only path that deletes disk."""
    wall = time.time()                    # t.updated is wall-clock, not loop time
    for mid, m in list(_meetings.items()):
        if _conns.get(mid):               # someone is connected -> never evict
            continue
        idle = wall - m.last_activity()
        if should_evict(idle, m.is_live(wall, LIVE_WINDOW_S), LOBBY_WINDOW_S):
            _meetings.pop(mid, None)
            for k in [k for k in _streams if k[0] == mid]:
                _streams.pop(k, None)
            for k in [k for k in _last_dur if k[0] == mid]:
                _last_dur.pop(k, None)
            log.info("evicted idle meeting %s from memory (disk kept; idle %.0fs)", mid, idle)


async def _warmup():
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, diarize.diarize, np.zeros(SR, dtype="float32"), SR)
        await loop.run_in_executor(None, stream_asr.decode_window,
                                   np.zeros(stream_asr.SR, dtype="float32"))
        log.info("FunASR diarization + streaming ASR warmed up")
    except Exception as e:  # noqa: BLE001
        log.warning("warmup failed: %s", e)


@app.on_event("startup")
async def _startup():
    _resume_meetings()          # reload existing meetings so they persist across restarts
    asyncio.create_task(_warmup())
    asyncio.create_task(diarization_worker())
    log.info("multi-track meeting backend up; data=%s cadence=%ss", ROOT, DIARIZE_EVERY)


@app.get("/health")
def health():
    return {"status": "ok", "meetings": len(_meetings)}


@app.get("/summary/templates")
def summary_templates():
    """摘要模板 list for the front-end dropdown (key/name/description only)."""
    return {"templates": templates.list_templates(), "default": templates.DEFAULT_TEMPLATE}


@app.post("/summary/messages")
async def summary_messages(payload: dict):
    """Assemble the LLM chat body for a chosen template + transcript.

    Body: {"template": "<key>", "transcript": "講者:內容\\n..."}. Returns a
    ready-to-send LiteLLM /api/chat body (model/temperature/max_tokens/messages).
    The backend owns the template prompt; the browser only relays the result.
    """
    transcript = (payload.get("transcript") or "").strip()
    if not transcript:
        return {"error": "empty transcript"}
    template = payload.get("template") or templates.DEFAULT_TEMPLATE
    return templates.build_messages(template, transcript)


@app.get("/meetings")
def meetings():
    """Active meeting list for the lobby."""
    out = []
    now = time.time()
    for mid, m in _meetings.items():
        ppl = [p for p in m.participants()]
        # "live" = a track is actively RECORDING right now (active + has audio +
        # an audio frame within LIVE_WINDOW_S). A standby join (active but no
        # audio) or a paused/old track does NOT count. (shared with auto-cleanup)
        live = m.is_live(now, LIVE_WINDOW_S)
        # "ended" only if nothing is actively recording (has audio); a standby
        # join must not flip a meeting back to 進行中.
        ended = not any(t.status == "active" and t.has_audio() for t in m.tracks.values())
        out.append({"id": mid, "title": m.title, "participants": len(ppl),
                    "names": [p["name"] for p in ppl], "created": int(m.created),
                    "started_at": int(m.started_at()), "ended": ended, "live": live})
    out.sort(key=lambda x: -x["started_at"])      # newest first (reliable time)
    return {"meetings": out}


@app.delete("/meetings/{mid}")
async def delete_meeting(mid: str):
    """Manual cleanup (lobby 清理 button): remove a meeting from the list AND
    delete its on-disk recording. Irreversible."""
    if not valid_id(mid):                 # reject path-traversal ids outright
        return {"ok": False, "deleted": None}
    for ws in list(_conns.get(mid, ())):
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
    _meetings.pop(mid, None)
    _conns.pop(mid, None)
    for k in [k for k in _streams if k[0] == mid]:
        _streams.pop(k, None)
    for k in [k for k in _last_dur if k[0] == mid]:
        _last_dur.pop(k, None)
    deleted = None
    d = (ROOT / mid).resolve()
    if d.parent == ROOT.resolve() and d.is_dir():   # guard against path traversal
        shutil.rmtree(d, ignore_errors=True)
        deleted = mid
        log.info("manually cleaned meeting %s (memory + disk)", mid)
    return {"ok": True, "deleted": deleted}


@app.websocket("/ws/meeting")
async def ws_meeting(ws: WebSocket):
    q = ws.query_params
    mid = q.get("id")
    track_id = q.get("track")                       # None => viewer
    # H2: id/track become on-disk dir names -> whitelist them (block path
    # traversal) BEFORE accepting. A viewer omits track (None) and is allowed.
    if not valid_id(mid) or (track_id is not None and not valid_id(track_id)):
        await ws.close(code=4000)
        return
    await ws.accept()
    loop = asyncio.get_running_loop()
    m = get_meeting(mid, q.get("title", ""))
    t = None
    if track_id:
        t = m.get_track(track_id, q.get("name", ""), q.get("mode", "room"))
        if q.get("device"):
            t.set_device(q.get("device"))
    _conns.setdefault(mid, set()).add(ws)
    await ws.send_json(m.merged())
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if (b := msg.get("bytes")) is not None:
                if not t or t.status != "active":
                    continue
                t.append_pcm(b)
                st = _stream(mid, track_id)
                arr = np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0
                # keep only the last WINDOW_S seconds; re-decode it every STEP_S
                # of new audio with the accurate offline model (live caption).
                st["buf"] = np.concatenate([st["buf"], arr])[-stream_asr.WINDOW_SAMPLES:]
                st["since"] += arr.shape[0]
                if st["since"] >= stream_asr.STEP_SAMPLES:
                    st["since"] = 0
                    text = await loop.run_in_executor(
                        None, stream_asr.decode_window, st["buf"], t.device)
                    if text:
                        # room captions span un-attributed audio (diarization
                        # hasn't run yet), so never label them with a person's
                        # name — stay consistent with the Speaker N transcript.
                        label = (t.name or "講者") if t.mode == "device" else "房間麥克風"
                        await broadcast_msg(mid, {"type": "caption", "key": track_id,
                                                  "label": label, "text": _to_traditional(text)})
            elif (txt := msg.get("text")) is not None:
                try:
                    data = json.loads(txt)
                except ValueError:
                    continue
                kind = data.get("type")
                tk = m.tracks.get(data.get("track") or track_id)
                if kind == "rename" and tk:
                    tk.rename(data["speaker_id"], str(data.get("name", "")).strip())
                    await broadcast(mid)
                elif kind == "set_speakers" and tk:
                    tk.set_speakers(data.get("n"))
                    if tk.duration() >= MIN_AUDIO_S:
                        segs = await loop.run_in_executor(None, diarize.diarize, tk.get_audio(), SR, tk.effective_spk_num(), tk.device)
                        if segs:
                            tk.update_transcript(segs)
                            await broadcast(mid)
                elif kind == "set_device" and tk:
                    tk.set_device(data.get("device"))
                    _stream(mid, tk.id)["buf"] = np.zeros(0, np.float32)
                    await broadcast(mid)
                elif kind == "finalize":
                    for tid, tr in m.tracks.items():
                        if tr.duration() >= MIN_AUDIO_S:
                            segs = await loop.run_in_executor(None, diarize.diarize, tr.get_audio(), SR, tr.effective_spk_num(), tr.device)
                            if segs:
                                tr.update_transcript(segs)
                    await broadcast(mid)
    except WebSocketDisconnect:
        pass
    finally:
        _conns.get(mid, set()).discard(ws)
