"""Voices that act. Google's free Gemini voices take stage directions ("panicking, almost in tears") for every line.

The free quota is small (about 10 requests a day per model, 2 people per request), so a whole video is recorded in one or
two requests and then cut into lines. They talk slower than people do in Shorts, so every line gets a quicker pace.
Without a key, or when today's requests are used up, tts.py's local voices speak.
"""
from __future__ import annotations

import base64
import logging
import re
import subprocess
import time
from pathlib import Path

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
# Words per second, silences included, and how much a line may be sped up to get there.
PACE, SLOW, FAST = (3.3, 1.18), (2.8, 1.08), (3.7, 1.22)
IS_SLOW = re.compile(r"slow|taking (his|her|their|its) time|drawn|dragg|sleep|mumbl|whisper|pause|tired|exhausted", re.I)
IS_FAST = re.compile(r"fast|quick|panic|rush|frantic|breath|shout|scream|snapp", re.I)


def _sound(data: bytes, mime: str) -> tuple[np.ndarray, int]:
    """What came back as samples. It's either bare samples or a wav file, and a wav file ends with a signed note that says who
    made it (C2PA). Only its "data" is sound: read as samples, that note is a loud hiss after the last word."""
    rate = int((re.search(r"rate=(\d+)", mime) or [0, 24000])[1])
    if data[:4] == b"RIFF":
        at, found = 12, b""
        while at + 8 <= len(data):
            name, size = data[at:at + 4], int.from_bytes(data[at + 4:at + 8], "little")
            if name == b"fmt ":
                kind, channels, rate = (int.from_bytes(data[at + 8 + a:at + 8 + b], "little") for a, b in ((0, 2), (2, 4), (4, 8)))
                if kind not in (1, 0xFFFE) or channels != 1 or data[at + 22:at + 24] != b"\x10\x00":
                    raise RuntimeError(f"a kind of sound file we don't know ({kind}, {channels} channels)")
            elif name == b"data":
                found += data[at + 8:at + 8 + size]
            at += 8 + size + size % 2
        data = found
    return np.frombuffer(data[:len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768, rate


def _request(model: str, lines: list[dict], cast: dict, key: str, timeout: float) -> tuple[np.ndarray, int]:
    names = list(dict.fromkeys(x["who"] for x in lines))

    def voice(who):
        return {"prebuiltVoiceConfig": {"voiceName": cast[who]["voice"]}}

    def style(x):
        return "; ".join(filter(None, [cast[x["who"]].get("style", ""), x["how"], "" if IS_SLOW.search(x["how"]) else "talks fast, no pauses"]))

    parts = [{"text": x["text"], "speechMetadata": {"speaker": x["who"], "style": style(x)}} for x in lines]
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
    pieces = [base64.b64decode(s["data"]) for s in sound]
    if not all(p[:4] == b"RIFF" for p in pieces):  # one recording in several parts
        pieces = [b"".join(pieces)]
    got = [_sound(p, sound[0].get("mimeType", "")) for p in pieces]
    return np.concatenate([a for a, _ in got]), got[0][1]


def _cut(audio: np.ndarray, rate: int, lines: list[dict]) -> tuple[list[np.ndarray], bool] | None:
    """One recording into its lines, and whether every line was read as written; None when it's no use (a line is missing)."""
    pieces, marks = [(0, len(audio))], [1.0]
    if len(lines) > 1:
        got = align.split(audio, rate, [x["text"] for x in lines])
        if not got:
            return None
        pieces, marks = got
    out, wrong = [], 0
    for x, (a, b), mark in zip(lines, pieces, marks):
        p = tts._trim(tts._resample(audio[a:b], rate), 0.012, 0.04)
        n = sum(len(align.spoken(w)) for w in x["text"].split())
        if not 0.12 * n < len(p) / RATE < 1.1 * n + 1.2:
            log.warning("A line came out %.1fs long for %d words", len(p) / RATE, n)
            return None
        wrong += mark < align.GOOD
        out.append(p)
    return None if wrong > len(lines) / 5 else (out, not wrong)


def perform(lines: list[dict], cfg: Config, deadline: float, keep: Path | None = None) -> list[np.ndarray | None]:
    """lines: [{who, text, how, narrator}]. Returns a recording per line, None where the local voices have to step in.
    keep: a folder for the uncut recordings, so a cut that went wrong can be looked into without using up requests. A recording
    of these lines that's already in there is used again."""
    setup, key = cfg.get("acting_voices") or {}, secret("GEMINI_API_KEY")
    out: list[np.ndarray | None] = [None] * len(lines)
    cast = dict(setup.get("cast") or {})
    for x in lines:
        if x["who"] == "narrator" and x.get("narrator") in (setup.get("narrator") or {}):
            cast["narrator"] = setup["narrator"][x["narrator"]]
    people = [w for w in dict.fromkeys(x["who"] for x in lines) if w in cast]
    if not key or not people or not setup.get("enabled", True):
        return out
    models = list(setup.get("models") or [])
    for i in range(0, len(people), 2):
        pair = people[i:i + 2]
        idx = [k for k, x in enumerate(lines) if x["who"] in pair]
        part, spare = [lines[k] for k in idx], None
        for old in sorted(keep.glob(f"{'-'.join(pair)}-gemini*.flac"), key=lambda q: "-odd" in q.name) if keep else []:
            import soundfile as sf

            got = _cut(*sf.read(old, dtype="float32"), part)
            if got and (got[1] or "-odd" in old.name):  # the same words as in the script
                spare = got[0]
                log.info("Using a recording we already have: %s", old.name)
                break
        for model in [] if spare else list(models) + list(models):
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
            got = _cut(audio, rate, part)
            if keep:
                _save(keep / f"{'-'.join(pair)}-{model}{'' if got and got[1] else '-odd'}.flac", audio, rate)
            if got and got[1]:
                spare = got[0]
                log.info("%s: %d lines by %s", model, len(part), " and ".join(pair))
                break
            spare = spare or (got and got[0])
            log.info("%s: a line wasn't read as written, trying again", model)
        for k, p in zip(idx, spare or []):
            out[k] = p
    return out


def _save(path: Path, audio: np.ndarray, rate: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, rate)


def _pauses(x: np.ndarray) -> list[tuple[int, int]]:
    """Silences inside a line, in samples."""
    hop = RATE // 100
    n = len(x) // hop
    if n < 10:
        return []
    e = np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1))
    quiet = np.convolve(e, np.ones(3) / 3, mode="same") < .06 * np.percentile(e, 92)
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    return [(a * hop, b * hop) for a, b in zip(edges[::2], edges[1::2]) if a > 0 and b < n]


def quicken(x: np.ndarray, text: str, how: str) -> np.ndarray:
    """A line at the pace of a good Short: long silences get shorter, and a slow line speeds up a little at the same pitch."""
    words = len([w for w in text.split() if align.spoken(w)])
    slow = bool(IS_SLOW.search(how))
    want, most = SLOW if slow else FAST if IS_FAST.search(how) else PACE
    fine, fade = .30 if slow else .13, int(RATE * .004)
    out, last = [], 0
    for a, b in _pauses(x):
        cut = int(.7 * max(0, b - a - fine * RATE))  # the longest silence stays the longest
        if cut > 2 * fade:
            mid = (a + b) // 2
            piece = x[last:mid - cut // 2].copy()
            piece[-fade:] *= np.linspace(1, 0, fade)
            out.append(piece)
            last = mid - cut // 2 + cut
    out.append(x[last:])
    x = np.concatenate(out)
    speed = min(most, want / max(.1, words / (len(x) / RATE)))
    if words < 3 or speed < 1.03:  # "What?" is fine the way it is
        return x
    got = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0", "-af", f"atempo={speed:.3f}", "-f", "f32le", "pipe:1"],
                         input=x.astype("<f4").tobytes(), capture_output=True, check=True).stdout
    return np.frombuffer(got, dtype="<f4").astype(np.float32)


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
    got = perform(asked, cfg, time.time() + minutes * 60, Path(cache).parent / "recordings")
    got = [None if a is None else quicken(a, x["text"], x["how"]) for x, a in zip(asked, got)]
    # one person never changes voice halfway
    lost = {x["who"] for x, a in zip(asked, got) if a is None}
    out = []
    for x, a in zip(lines, got):
        if a is None or x["who"] in lost:
            a = tts._trim(tts.say(x["text"], x["preset"], cache), 0.01, 0.03)
        a = _level(np.asarray(a, dtype=np.float32))
        out.append(robot(a) if x["who"] == "bot" else a)
    return out
