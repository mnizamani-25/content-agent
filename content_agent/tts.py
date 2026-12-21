"""Free, local voiceover with Kokoro (open-source text-to-speech, runs on the CPU).

The model (~120 MB) downloads once from GitHub and is cached between runs.
"""
from __future__ import annotations

import logging
import re
import urllib.request
import numpy as np

from .config import ROOT

log = logging.getLogger(__name__)

MODEL_DIR = ROOT / "models"
RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
FILES = ["kokoro-v1.0.int8.onnx", "voices-v1.0.bin"]
SAMPLE_RATE = 24000

_kokoro = None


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
    return re.sub(r"\s+", " ", text.replace("*", "")).strip()


def speak(text: str, voice: str = "am_michael", speed: float = 1.08) -> np.ndarray:
    samples, sr = _model().create(_clean(text), voice=voice, speed=speed, lang="en-us")
    assert sr == SAMPLE_RATE
    return samples.astype(np.float32)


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
