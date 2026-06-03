"""FunASR speaker-diarization wrapper (CPU).

Loads the FunASR pipeline once (paraformer/seaco ASR + fsmn-VAD + ct-punc +
CAM++ speaker model) and runs it over a whole audio buffer, returning sentence
segments tagged with a per-run speaker cluster id + start/end times. Cross-run
speaker-id STABILITY is handled by the caller (session.py) via time-overlap
stitching — here we just return this run's raw clusters.

Validated on GB10 aarch64 / CPU (2026-05-31): RTF ~0.09; correctly separates
speakers from a single mono mic.
"""
import logging
import os
import threading

import numpy as np

log = logging.getLogger("meeting.diarize")

_models: dict[str, object] = {}   # device -> AutoModel (loaded lazily per device)
_lock = threading.Lock()

# ---- C.6 fsmn-vad tuning hook (confirmed mechanism; OFF by default) ---------
# funasr 1.3.9 AutoModel DOES accept vad_kwargs (overrides the fsmn-vad config,
# e.g. {"max_end_silence_time": 1000}). HOWEVER: this pipeline runs spk_mode=
# "punc_segment", so diarization segments are split by PUNCTUATION (ct-punc),
# not by VAD silence. A/B tests on real data-mt room recordings (104s/89s)
# showed max_end_silence_time 800 vs 1000 vs 1200 produced IDENTICAL segments /
# switches / speakers — i.e. VAD tuning does NOT reduce over-segmentation here.
# So we do NOT force any override (no benefit, avoid blind tuning). The hook is
# kept for future audio that genuinely has long intra-utterance pauses: set
# DIAR_VAD_MAX_END_SIL_MS=<ms> to override. Real de-fragmentation comes from the
# C.4 display smoothing in session.py.  (See diar-c4-c6.md.)
def _vad_kwargs() -> dict:
    kw: dict = {}
    ms = os.environ.get("DIAR_VAD_MAX_END_SIL_MS", "").strip()
    if ms and int(ms) != 800:           # only override when explicitly asked
        kw["max_end_silence_time"] = int(ms)
    return kw


VAD_KWARGS = _vad_kwargs()


def resolve_device(pref: str | None = None) -> str:
    """Pick a valid device. GPU is ~7x faster here (103s audio: 8.3s CPU ->
    1.2s GPU) and the Blackwell GPU is mostly idle. Falls back to cpu if cuda
    is unavailable."""
    pref = pref or os.environ.get("MEETING_DEVICE", "cuda")
    if pref == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:  # noqa: BLE001
            pass
        return "cpu"
    return "cpu"


def load_model(dev: str | None = None):
    """Lazily build a FunASR diarization AutoModel per device (cuda/cpu)."""
    dev = resolve_device(dev)
    if dev not in _models:
        with _lock:
            if dev not in _models:
                from funasr import AutoModel
                log.info("loading FunASR diarization pipeline (%s, vad_kwargs=%s)…", dev, VAD_KWARGS)
                _models[dev] = AutoModel(
                    model="paraformer-zh",
                    vad_model="fsmn-vad",
                    vad_kwargs=VAD_KWARGS,          # C.6 conservative over-seg tuning
                    punc_model="ct-punc",
                    spk_model="cam++",
                    device=dev,
                    disable_update=True,
                )
                log.info("FunASR pipeline ready (%s)", dev)
    return _models[dev]


def diarize(audio: np.ndarray, sr: int = 16000, preset_spk_num: int | None = None, dev: str | None = None) -> list[dict]:
    """Run diarization over a mono float32 buffer.

    `preset_spk_num`: if set, force exactly this many speakers (FunASR oracle
    clustering). Without it FunASR auto-estimates and tends to OVER-segment on
    single-mic / short-utterance audio (e.g. 10 speakers for ~3 people), so
    telling it the participant count dramatically improves quality.

    Returns segments sorted by start time:
      [{"spk": <int run-local cluster>, "text": str, "start": float, "end": float}]
    Times are seconds. Empty list if nothing recognized.
    """
    model = load_model(dev)
    kwargs = {"input": audio, "fs": sr, "batch_size_s": 300}
    if preset_spk_num and preset_spk_num > 0:
        kwargs["preset_spk_num"] = int(preset_spk_num)
    # FunASR is not re-entrant; serialize calls (one worker per process anyway).
    with _lock:
        res = model.generate(**kwargs)
    if not res:
        return []
    info = res[0].get("sentence_info") or []
    out = []
    for s in info:
        text = (s.get("text") or "").strip()
        if not text:
            continue
        # FunASR timestamps are in ms; fall back to 0 if absent.
        start = _ms(s.get("start"))
        end = _ms(s.get("end"))
        out.append({"spk": int(s.get("spk", 0)), "text": text, "start": start, "end": end})
    out.sort(key=lambda x: x["start"])
    return out


def _ms(v) -> float:
    try:
        return round(float(v) / 1000.0, 3)
    except (TypeError, ValueError):
        return 0.0
