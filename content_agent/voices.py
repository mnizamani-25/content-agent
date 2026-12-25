"""Voices that act. Google's free Gemini voices take stage directions ("panicking, almost in tears") for every line.

The free quota is small (about 10 requests a day per model, 2 people per request), so a whole video is recorded in one or
two requests and then cut into lines. Without a key, or when today's requests are used up, tts.py's local voices speak.
"""
from __future__ import annotations

import base64
import logging
import re
import time

import numpy as np
import requests

from . import align, gemini, tts
from .config import Config, secret

log = logging.getLogger(__name__)

RATE = tts.SAMPLE_RATE
# How a line sounds when the script doesn't say.
HOW = {"happy": "cheerful and quick", "shocked": "shocked, voice jumping up", "angry": "annoyed, snapping", "panicking": "panicking, fast and high, out of breath",
       "crying": "whining, almost crying", "sleeping": "half asleep, mumbling", "thinking": "thinking out loud, slowly", "smug": "smug and self-satisfied, relaxed",
       "laughing": "trying not to laugh", "sweating": "nervous, trying to sound normal", "deadpan": "completely deadpan, flat, dry", "confused": "confused, voice rising",
       "sad": "disappointed and quiet", "neutral": "natural, conversational"}


def _request(model: str, lines: list[dict], cast: dict, key: str, timeout: float) -> tuple[np.ndarray, int]:
    names = list(dict.fromkeys(x["who"] for x in lines))

    def voice(who):
        return {"prebuiltVoiceConfig": {"voiceName": cast[who]["voice"]}}

    parts = [{"text": x["text"], "speechMetadata": {"speaker": x["who"], "style": f"{cast[x['who']].get('style', '')}; {x['how']}".strip("; ")}} for x in lines]
    speech: dict = {"languageCode": "en-US"}
    if len(names) == 1:
        speech["voiceConfig"] = voice(names[0])
        for p in parts:
            del p["speechMetadata"]["speaker"]
    else:
        speech["multiSpeakerVoiceConfig"] = {"speakerVoiceConfigs": [{"speaker": n, "voiceConfig": voice(n)} for n in names]}
    r = requests.post(f"{gemini.API}/models/{model}:generateContent", timeout=timeout, headers={"x-goog-api-key": key},
                      json={"contents": [{"role": "user", "parts": parts}], "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": speech}})
    data = r.json()
    if not r.ok:
        raise RuntimeError(f"{model}: {r.status_code} {str(data.get('error', {}).get('message', ''))[:200]}")
    got = (data.get("candidates") or [{}])[0]
    sound = [p["inlineData"] for p in got.get("content", {}).get("parts", []) if p.get("inlineData")]
    if not sound:
        raise RuntimeError(f"{model}: no sound came back ({got.get('finishReason') or data.get('promptFeedback')})")
    rate = int((re.search(r"rate=(\d+)", sound[0].get("mimeType", "")) or [0, 24000])[1])
    return np.frombuffer(b"".join(base64.b64decode(s["data"]) for s in sound), dtype="<i2").astype(np.float32) / 32768, rate


def _cut(audio: np.ndarray, rate: int, lines: list[dict]) -> list[np.ndarray] | None:
    """One recording into its lines; None when something's missing or was said twice."""
    if len(lines) == 1:
        pieces = [audio]
    else:
        spans = align.split(audio, rate, [x["text"] for x in lines])
        if not spans:
            return None
        pieces = [audio[a:b] for a, b in spans]
    out = []
    for x, p in zip(lines, pieces):
        p = tts._trim(tts._resample(p, rate), 0.012, 0.04)
        n = sum(len(align.spoken(w)) for w in x["text"].split())
        if not 0.12 * n < len(p) / RATE < 1.1 * n + 1.2:
            log.warning("A line came out %.1fs long for %d words", len(p) / RATE, n)
            return None
        out.append(p)
    return out


def perform(lines: list[dict], cfg: Config, deadline: float) -> list[np.ndarray | None]:
    """lines: [{who, text, how, narrator}]. Returns a recording per line, None where the local voices have to step in."""
    setup, key = cfg.get("acting_voices") or {}, secret("GEMINI_API_KEY")
    out: list[np.ndarray | None] = [None] * len(lines)
    cast = dict(setup.get("cast") or {})
    for x in lines:
        if x["who"] == "narrator" and x.get("narrator") in (setup.get("narrator") or {}):
            cast["narrator"] = setup["narrator"][x["narrator"]]
    people = [w for w in dict.fromkeys(x["who"] for x in lines) if w in cast]
    if not key or not people or not setup.get("on", True):
        return out
    models = list(setup.get("models") or [])
    for i in range(0, len(people), 2):
        pair = people[i:i + 2]
        idx = [k for k, x in enumerate(lines) if x["who"] in pair]
        part = [lines[k] for k in idx]
        for model in list(models) + list(models):
            if model in gemini._out or time.time() > deadline:
                continue
            try:
                audio, rate = _request(model, part, cast, key, min(180, max(10, deadline - time.time())))
            except (requests.RequestException, ValueError, KeyError) as e:
                log.info("%s didn't answer (%s)", model, type(e).__name__)
                continue
            except RuntimeError as e:
                log.info("%s", e)
                if re.search(r": (404|400|403) |PerDay|per day|quota", str(e)):
                    gemini._out.add(model)
                else:
                    time.sleep(12)
                continue
            pieces = _cut(audio, rate, part)
            if pieces:
                log.info("%s: %d lines by %s", model, len(part), " and ".join(pair))
                for k, p in zip(idx, pieces):
                    out[k] = p
                break
            log.info("%s: couldn't cut the recording into its lines, trying again", model)
    return out


def _level(x: np.ndarray, target: float = 0.11) -> np.ndarray:
    """Every line equally loud, measured on the parts where someone's talking."""
    hop = RATE // 50
    if len(x) < hop * 2:
        return x
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x) - hop, hop)])
    loud = e[e > max(1e-4, e.max() * .18)]
    x = x * min(12.0, target / max(1e-4, float(np.sqrt(np.mean(loud ** 2)))))
    return np.tanh(x * 1.25) / 1.25  # rounds off the sharpest peaks


def robot(x: np.ndarray) -> np.ndarray:
    """A light metallic colour for the robot; still easy to understand."""
    d, t = int(RATE * .0075), np.arange(len(x)) / RATE
    y = x.copy()
    y[d:] += .42 * x[:-d]
    y[2 * d:] -= .20 * x[:-2 * d]
    return (y * (1 + .16 * np.sign(np.sin(2 * np.pi * 62 * t))) * .8).astype(np.float32)


def record(lines: list[dict], cfg: Config, cache, minutes: float = 6) -> list[np.ndarray]:
    """Every line spoken: acted if possible, otherwise with the local voices. lines: [{who, text, mood, how, preset}]."""
    asked = [{"who": x["who"], "text": tts._clean(x["text"]), "how": x.get("how") or HOW.get(x.get("mood", ""), HOW["neutral"]),
              "narrator": x["preset"].get("name", "")} for x in lines]
    got = perform(asked, cfg, time.time() + minutes * 60)
    # one person never changes voice halfway
    lost = {x["who"] for x, a in zip(asked, got) if a is None}
    out = []
    for x, a in zip(lines, got):
        if a is None or x["who"] in lost:
            a = tts._trim(tts.say(x["text"], x["preset"], cache), 0.01, 0.03)
        a = _level(np.asarray(a, dtype=np.float32))
        out.append(robot(a) if x["who"] == "bot" else a)
    return out
