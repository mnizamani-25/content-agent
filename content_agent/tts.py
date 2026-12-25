"""Free, local voiceover.

Two open-source engines, both run on the CPU with no credits:
- Kokoro (always available, fast). The model (~120 MB) downloads once from GitHub and is cached.
- Chatterbox (expressive, has an emotion setting, ~5x slower). Used when the CHATTERBOX_PYTHON
  environment variable points at a Python that has `chatterbox-tts` installed (the daily workflow sets it up).
  If it isn't available or fails, the line is spoken with Kokoro instead.

Voices are presets in config.yaml (`voices`), and each script picks one by name.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

from .config import ROOT

log = logging.getLogger(__name__)

MODEL_DIR = ROOT / "models"
RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
FILES = ["kokoro-v1.0.int8.onnx", "voices-v1.0.bin"]
SAMPLE_RATE = 24000
FALLBACK_VOICE = "am_fenrir"
REFERENCE_TEXT = ("Okay, so here's the thing nobody tells you. It's actually really simple, and once you "
                  "see it, you can't unsee it. Let me show you how it works, step by step.")

_kokoro = None
_worker: subprocess.Popen | None = None


def _model():
    global _kokoro
    if _kokoro is None:
        from kokoro_onnx import Kokoro

        MODEL_DIR.mkdir(exist_ok=True)
        for f in FILES:
            dest = MODEL_DIR / f
            if not dest.exists():
                log.info("Downloading voice model %s", f)
                urllib.request.urlretrieve(f"{RELEASE}/{f}", dest)
        _kokoro = Kokoro(str(MODEL_DIR / FILES[0]), str(MODEL_DIR / FILES[1]))
    return _kokoro


def _clean(text: str) -> str:
    """Only what's said: no *asterisks*, no [sound] cues."""
    return re.sub(r"\s+", " ", re.sub(r"\[[a-z_ ]+\]", " ", text).replace("*", "")).strip()


def speak(text: str, voice: str = "am_michael", speed: float = 1.08) -> np.ndarray:
    """Kokoro voice."""
    samples, sr = _model().create(_clean(text), voice=voice, speed=speed, lang="en-us")
    assert sr == SAMPLE_RATE
    return samples.astype(np.float32)


def chatterbox_available() -> bool:
    exe = os.environ.get("CHATTERBOX_PYTHON")
    return bool(exe) and Path(exe).exists()


def _chatterbox():
    global _worker
    if _worker is None or _worker.poll() is not None:
        script = ROOT / "scripts" / "chatterbox_worker.py"
        _worker = subprocess.Popen([os.environ["CHATTERBOX_PYTHON"], str(script)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, text=True, bufsize=1)
        hello = _worker.stdout.readline()
        if not hello or not json.loads(hello).get("ready"):
            raise RuntimeError("Chatterbox didn't start")
    return _worker


def _reference(voice: str) -> Path:
    """A short Kokoro clip that Chatterbox copies the voice of (so it sounds like that Kokoro voice)."""
    path = MODEL_DIR / f"ref-{voice}.wav"
    if not path.exists():
        import soundfile as sf

        MODEL_DIR.mkdir(exist_ok=True)
        sf.write(path, speak(REFERENCE_TEXT, voice, 1.0), SAMPLE_RATE)
    return path


def _resample(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return audio
    n = int(round(len(audio) * SAMPLE_RATE / sr))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def _trim(audio: np.ndarray, threshold: float = 0.01, keep: float = 0.05) -> np.ndarray:
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if not len(loud):
        return audio
    pad = int(keep * SAMPLE_RATE)
    return audio[max(0, loud[0] - pad): loud[-1] + pad]


def speak_chatterbox(text: str, out: Path, exaggeration: float, cfg_weight: float, like: str | None) -> np.ndarray:
    import soundfile as sf

    w = _chatterbox()
    req = {"text": _clean(text), "out": str(out), "exaggeration": exaggeration, "cfg_weight": cfg_weight,
           "reference": str(_reference(like)) if like else None}
    w.stdin.write(json.dumps(req) + "\n")
    reply = json.loads(w.stdout.readline() or '{"ok": false, "error": "worker stopped"}')
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error"))
    audio, sr = sf.read(out, dtype="float32")
    audio = _trim(_resample(audio, sr))
    # Chatterbox sometimes stops early. A line should take at least ~0.22s per word.
    if len(audio) / SAMPLE_RATE < 0.22 * len(_clean(text).split()):
        raise RuntimeError("Chatterbox cut the line short")
    return audio


def preset(cfg, name: str | None) -> dict:
    voices = cfg.get("voices") or []
    for v in voices:
        if v["name"] == name:
            return v
    if name:
        log.warning("Unknown voice %r; using the default", name)
    default = cfg.get("default_voice")
    return next((v for v in voices if v["name"] == default), None) or {
        "name": "default", "engine": "kokoro", "voice": cfg.get("voice", FALLBACK_VOICE), "speed": cfg.get("voice_speed", 1.1)}


def say(text: str, p: dict, cache: Path) -> np.ndarray:
    """Speak one line with a voice preset. Results are cached, so re-renders don't redo unchanged lines."""
    import soundfile as sf

    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(json.dumps([_clean(text), p], sort_keys=True).encode()).hexdigest()[:16]
    path = cache / f"{key}.wav"
    if path.exists():
        return sf.read(path, dtype="float32")[0]
    audio = None
    if p.get("engine") == "chatterbox":
        if chatterbox_available():
            for attempt in range(2):
                try:
                    audio = speak_chatterbox(text, cache / f"{key}-raw.wav", p.get("exaggeration", 0.6),
                                             p.get("cfg_weight", 0.3), p.get("like"))
                    break
                except Exception as e:
                    log.warning("Chatterbox failed (%s), try %d", e, attempt + 1)
        else:
            log.warning("Chatterbox isn't installed here; using Kokoro for voice %s", p["name"])
        if audio is None:
            audio = speak(text, p.get("like") or FALLBACK_VOICE, p.get("speed", 1.12))
    else:
        audio = speak(text, p.get("voice", FALLBACK_VOICE), p.get("speed", 1.1))
    sf.write(path, audio, SAMPLE_RATE)
    return audio


def word_times(text: str, seconds: float, lead: float = 0.05) -> list[dict]:
    """Estimate when each word is spoken, weighting by length and pausing at punctuation."""
    words = _clean(text).split()
    if not words:
        return []
    weights = [len(re.sub(r"[^\w]", "", w)) + 2 + (3 if re.search(r"[.,!?;:]$", w) else 0) for w in words]
    total, t, out = sum(weights), lead, []
    span = max(0.1, seconds - lead)
    for w, wt in zip(words, weights):
        d = span * wt / total
        out.append({"w": w, "s": round(t, 3), "e": round(t + d, 3)})
        t += d
    return out
