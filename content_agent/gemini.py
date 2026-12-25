"""Gemini (free tier) is the agents' eyes and ears: it can open public YouTube links, which GitHub's servers can't.

Free models are often "busy" (503) or out of today's free requests (429), so every question goes to the next model
in config.yaml when one doesn't answer, and round again after a pause until the deadline.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

import requests

from .config import Config, secret

log = logging.getLogger(__name__)

API = "https://generativelanguage.googleapis.com/v1beta"

_out: set[str] = set()  # models that are gone or out of free requests, skipped for the rest of this run


class CantWatch(RuntimeError):
    """The video itself is the problem (private, removed, blocked): trying again won't help."""


def models(cfg: Config) -> list[str]:
    return list(dict.fromkeys([cfg.get("gemini_model", "gemini-flash-latest"), *cfg.get("gemini_backup_models", [])]))


def _is_json(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def ask(video: str | Path | None, prompt: str, names: list[str], deadline: float, *, start: int | None = None, end: int | None = None,
        exact: bool = False, sharp: bool = False, as_json: bool = False, good: Callable[[str], bool] | None = None) -> tuple[str, str]:
    """Ask about a YouTube link, a video file of ours, or (None) no video at all. Returns (answer, the model that gave it).

    start, end: only watch these seconds of it. exact: write down what's there, without getting creative.
    sharp: look at the frames in full resolution, to read small text. good: says whether an answer is usable; without it,
    any answer is, or any JSON object if that's what we asked for."""
    good = good or (_is_json if as_json else bool)
    parts: list[dict] = [{"text": prompt}]
    if isinstance(video, Path):
        parts.insert(0, {"inline_data": {"mime_type": "video/mp4", "data": base64.b64encode(video.read_bytes()).decode()}})
    elif video:
        parts.insert(0, {"file_data": {"file_uri": video}})
        if end is not None:
            parts[0]["video_metadata"] = {"start_offset": f"{start or 0}s", "end_offset": f"{end}s"}
    settings: dict = {"maxOutputTokens": 32000}
    if exact:
        settings["temperature"] = 0
    if sharp:
        settings["mediaResolution"] = "MEDIA_RESOLUTION_HIGH"
    if as_json:
        settings["responseMimeType"] = "application/json"
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": settings}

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
