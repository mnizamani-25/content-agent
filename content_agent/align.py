"""Finds out exactly when every word (and every sound in it) is said, by matching a recording to its text.

Uses PocketSphinx, a small free speech model that comes with its own English data and runs offline in a second or two.
Captions then pop up on the word, and mouths make the right shapes.
"""
from __future__ import annotations

import logging
import re

import numpy as np

log = logging.getLogger(__name__)

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
# Rough letter sounds, only for words the dictionary doesn't have (names, made-up words).
PAIRS = {"sh": "SH", "ch": "CH", "th": "TH", "ph": "F", "oo": "UW", "ee": "IY", "ea": "IY", "ou": "AW", "ow": "OW", "ai": "EY", "ay": "EY", "oy": "OY", "oi": "OY", "ck": "K", "qu": "K W"}
LETTERS = {"a": "AE", "b": "B", "c": "K", "d": "D", "e": "EH", "f": "F", "g": "G", "h": "HH", "i": "IH", "j": "JH", "k": "K", "l": "L", "m": "M", "n": "N", "o": "OW", "p": "P",
           "q": "K", "r": "R", "s": "S", "t": "T", "u": "AH", "v": "V", "w": "W", "x": "K S", "y": "IY", "z": "Z"}


def number(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (f" {ONES[n % 10]}" if n % 10 else "")
    if n < 1000:
        return f"{ONES[n // 100]} hundred" + (f" {number(n % 100)}" if n % 100 else "")
    for size, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            return f"{number(n // size)} {name}" + (f" {number(n % size)}" if n % size else "")
    return ""


def spoken(word: str) -> list[str]:
    """A written word the way it's said: "$9,999" -> nine thousand nine hundred ninety nine dollars."""
    w = word.lower().replace("’", "'").replace("&", " and ").replace("#", "number ").replace("%", " percent").replace("+", " plus ")
    money = "$" in w
    w = re.sub(r"(?<=\d),(?=\d)", "", w.replace("$", ""))

    def say(m):
        whole, _, rest = m.group(0).partition(".")
        out = number(int(whole)) if len(whole) < 13 else " ".join(ONES[int(c)] for c in whole)
        return f" {out} " + ("point " + " ".join(ONES[int(c)] for c in rest) + " " if rest else "")

    w = re.sub(r"\d+(?:\.\d+)?", say, w)
    w = re.sub(r"[^a-z' ]", " ", w) + (" dollars" if money else "")
    return [t for t in (x.strip("'") for x in w.split()) if t]


def _sounds(word: str) -> str:
    out, i = [], 0
    word = re.sub(r"(.)\1{2,}", r"\1\1", word)  # "nooooo"
    while i < len(word):
        if word[i:i + 2] in PAIRS:
            out.append(PAIRS[word[i:i + 2]])
            i += 2
        else:
            if word[i] in LETTERS:
                out.append(LETTERS[word[i]])
            i += 1
    return " ".join(out) or "AH"


def _decoder():
    from pocketsphinx import Decoder

    return Decoder(samprate=16000, lm=None, loglevel="FATAL", beam=1e-80, wbeam=1e-60, pbeam=1e-80)


def _pcm(audio: np.ndarray, rate: int, pad: float) -> bytes:
    """16 kHz at a steady loudness, with a bit of near-silence around it (without it the last word can get lost)."""
    n = int(round(len(audio) * 16000 / rate))
    k = max(1, int(rate / 16000))
    x = np.convolve(audio, np.ones(k) / k, mode="same") if k > 1 else audio
    x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    x = np.pad(x / (float(np.max(np.abs(x))) or 1.0) * 0.8, int(pad * 16000))
    x += np.random.default_rng(1).normal(0, 1e-4, len(x))
    return (x * 32767).astype(np.int16).tobytes()


def _match(audio: np.ndarray, rate: int, said: list[list[str]], pad: float) -> list[tuple] | None:
    """(start, end, sounds) of every spoken word."""
    length, n = len(audio) / rate, sum(map(len, said))

    def sec(frame: int) -> float:
        return round(min(length, max(0.0, frame / 100 - pad)), 3)

    def run():
        d.start_utt()
        d.process_raw(pcm, full_utt=True)
        d.end_utt()

    d, pcm = _decoder(), _pcm(audio, rate, pad)
    for t in {t for group in said for t in group}:
        if d.lookup_word(t) is None:
            d.add_word(t, _sounds(t), True)
    d.set_align_text(" ".join(t for group in said for t in group))
    run()
    got = [(sec(w.start_frame), sec(w.end_frame + 1), []) for w in d.seg() if w.word[0] not in "<["]
    if len(got) != n:
        return None
    try:  # second pass: the sounds inside each word
        d.set_alignment()
        run()
        fine = [(sec(w.start), sec(w.start + w.duration), [[p.name, sec(p.start), sec(p.start + p.duration)] for p in w if p.name != "SIL"])
                for w in d.get_alignment() if w.name[0] not in "<["]
        return fine if len(fine) == n else got
    except RuntimeError:
        return got


def words(audio: np.ndarray, rate: int, text: str) -> list[dict] | None:
    """[{w, s, e, p: [[sound, start, end], ...]}] for each written word, or None if it couldn't be matched."""
    shown = [w for w in re.sub(r"\s+", " ", text.replace("*", "")).strip().split() if spoken(w)]
    if not shown or len(audio) < rate * .15:
        return None
    said, got = [spoken(w) for w in shown], None
    for pad in (0.25, 0.1, 0.0):
        try:
            new = _match(audio, rate, said, pad)
        except Exception as e:
            log.info("Matching words failed (%s: %s)", type(e).__name__, e)
            continue
        got = new or got
        if new and any(x[2] for x in new):
            break
    if not got:
        log.warning("Couldn't match the words to the voice: %s", text[:60])
        return None
    out, k = [], 0
    for w, group in zip(shown, said):
        part = got[k:k + len(group)]
        k += len(group)
        out.append({"w": w, "s": part[0][0], "e": part[-1][1], "p": [q for x in part for q in x[2]]})
    return out


def split(audio: np.ndarray, rate: int, lines: list[str]) -> list[tuple[int, int]] | None:
    """Where each line starts and ends in one long recording, in samples. Cuts at the quietest moment between two lines."""
    got = words(audio, rate, " ".join(lines))
    if not got:
        return None
    counts = [len([w for w in ln.replace("*", "").split() if spoken(w)]) for ln in lines]
    hop = rate // 100
    level = np.array([np.sqrt(np.mean(audio[i:i + hop] ** 2)) for i in range(0, len(audio) - hop, hop)])
    level = np.convolve(level, np.ones(5) / 5, mode="same")
    cuts, k = [0], 0
    for c in counts[:-1]:
        k += c
        a, b = int(got[k - 1]["e"] * 100) - 8, int(got[k]["s"] * 100) + 8
        a, b = max(0, a), min(len(level) - 1, max(a + 1, b))
        cuts.append((a + int(np.argmin(level[a:b + 1]))) * hop)
    cuts.append(len(audio))
    return list(zip(cuts, cuts[1:]))
