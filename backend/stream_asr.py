"""Live-caption ASR via sliding-window OFFLINE decode.

Earlier this used FunASR's `paraformer-zh-streaming` (a small low-latency model)
for incremental captions. On real, accented or noisy Chinese speech that model
is markedly inaccurate (e.g. it emitted "function麦克风" / "变车出来" where the
full model correctly heard "房间麦克风" / "变身出来"). Since the GB10 GPU decodes
the *accurate* `paraformer-zh` model at ~90ms for an 8s window, we instead keep a
short rolling buffer of recent audio per track and re-decode it every ~1.5s with
the full model. The caption is the recognized text of the last WINDOW seconds —
far more accurate, and it self-corrects as more context arrives. Speaker
attribution + the permanent transcript still come from the slower diarization
pass (diarize.py).
"""
import threading

SR = 16000
WINDOW_S = 8.0                       # seconds of context decoded per caption
STEP_S = 1.5                         # decode cadence (seconds of new audio)
WINDOW_SAMPLES = int(WINDOW_S * SR)
STEP_SAMPLES = int(STEP_S * SR)

_models: dict[str, object] = {}      # device -> offline AutoModel (asr + vad)
_lock = threading.Lock()


def load_model(dev: str | None = None):
    """Accurate offline recogniser (paraformer-zh + VAD, no spk/punc) per device.
    Separate object from diarize.py's pipeline so live captions never block the
    diarization pass and vice-versa."""
    from diarize import resolve_device
    dev = resolve_device(dev)
    if dev not in _models:
        with _lock:
            if dev not in _models:
                from funasr import AutoModel
                _models[dev] = AutoModel(model="paraformer-zh", vad_model="fsmn-vad",
                                         device=dev, disable_update=True)
    return _models[dev]


def decode_window(window, dev: str | None = None) -> str:
    """Decode a float32 audio window (the last ~WINDOW_S seconds) → recognized
    text ("" if silence/none). Cheap enough to call every STEP_S seconds."""
    if window is None or len(window) < int(0.3 * SR):
        return ""
    m = load_model(dev)
    with _lock:
        r = m.generate(input=window, fs=SR, batch_size_s=300)
    return (r[0].get("text") or "").strip() if r else ""
