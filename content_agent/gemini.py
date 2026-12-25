"""Gemini (free tier) is the agents' eyes and ears: it can open public YouTube links, which GitHub's servers can't.

Free models are often "busy" (503) or out of today's free requests (429), so every question goes to the next model
in config.yaml when one doesn't answer, and round again after a pause until the deadline.
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable

import requests

from .config import Config, secret

log = logging.getLogger(__name__)

API = "https://generativelanguage.googleapis.com/v1beta"

_out: set[str] = set()  # models that are gone or out of free requests, skipped for the rest of this run


class CantWatch(RuntimeError):
    """The video itself is the problem (private, removed, blocked): trying again won't help."""


def models(cfg: Config) -> list[str]:
    return list(dict.fromkeys([cfg.get("gemini_model", "gemini-flash-latest"), *cfg.get("gemini_backup_models", [])]))


def ask(url: str, prompt: str, names: list[str], deadline: float, *, start: int | None = None, end: int | None = None,
        sharp: bool = False, as_json: bool = False, good: Callable[[str], bool] = bool) -> tuple[str, str]:
    """Ask about a YouTube video, or the part from `start` to `end` seconds. Returns (answer, the model that gave it).

    sharp: look at the frames in full resolution, to read small text. good: says whether an answer is usable."""
    video: dict = {"file_data": {"file_uri": url}}
    if end is not None:
        video["video_metadata"] = {"start_offset": f"{start or 0}s", "end_offset": f"{end}s"}
    settings: dict = {"temperature": 0, "maxOutputTokens": 32000}
    if sharp:
        settings["mediaResolution"] = "MEDIA_RESOLUTION_HIGH"
    if as_json:
        settings["responseMimeType"] = "application/json"
    body = {"contents": [{"role": "user", "parts": [video, {"text": prompt}]}], "generationConfig": settings}

    wait, last = 15, "no answer"
    while True:
        for name in names:
            left = deadline - time.time()
            if name in _out or left < 5:
                continue
            try:
                r = requests.post(f"{API}/models/{name}:generateContent", json=body, timeout=min(300, left),
                                  headers={"x-goog-api-key": secret("GEMINI_API_KEY") or ""})
                data = r.json()
            except (requests.RequestException, ValueError) as e:
                last = f"{name}: {type(e).__name__}"  # never the exception's text: it can hold the request
                continue
            if r.ok:
                got = (data.get("candidates") or [{}])[0]
                text = "".join(p.get("text", "") for p in got.get("content", {}).get("parts", []) if not p.get("thought"))
                if got.get("finishReason") in (None, "STOP") and good(text):
                    return text, data.get("modelVersion", name)
                why = got.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason") or "empty"
                last = f"{name}: incomplete answer ({why})"
                continue
            error = data.get("error", {}) if isinstance(data, dict) else {}
            message = str(error.get("message", ""))
            last = f"{name}: {r.status_code} {message[:120]}"
            if r.status_code == 404 or (r.status_code == 429 and "PerDay" in json.dumps(error)):
                log.info("%s is out for today (%s)", name, r.status_code)
                _out.add(name)
            elif r.status_code == 403 or (r.status_code == 400 and re.search(r"video|file|uri|permission", message, re.I)):
                raise CantWatch(f"Gemini can't open it: {message[:200] or r.status_code}")
        if all(n in _out for n in names):
            raise RuntimeError(f"today's free Gemini requests are used up ({last})")
        if time.time() + wait > deadline:
            raise RuntimeError(f"Gemini stayed busy ({last})")
        log.info("Gemini is busy (%s); trying again in %ds", last, wait)
        time.sleep(wait)
        wait = min(wait * 2, 180)
