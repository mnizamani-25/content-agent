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

GOOD = .5  # a line that fits its text at least this well was read as written
# Silence before, silence after, hiss, and how much deeper we let it sound: what fails on one line with one of these works
# with another. The model knows grown-ups; it understands our lively voices, and the kid's most of all, better a bit deeper.
TRIES = ((.17, .2, 3e-4, .92), (.1, .1, 1e-3, .85), (.1, .1, 1e-3, 1), (.25, .1, 1e-4, .92), (.1, .3, 1e-4, .85), (.17, .2, 3e-4, 1), (0, .1, 1e-3, .78), (.1, 0, 1e-4, 1))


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


def _pcm(audio: np.ndarray, rate: int, front: float, back: float, hiss: float) -> bytes:
    """16 kHz at a steady loudness, with near-silence around it."""
    n = int(round(len(audio) * 16000 / rate))
    k = max(1, int(rate / 16000))
    x = np.convolve(audio, np.ones(k) / k, mode="same") if k > 1 else audio
    x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    x = np.pad(x / (float(np.max(np.abs(x))) or 1.0) * 0.8, (int(front * 16000), int(back * 16000)))
    x += np.random.default_rng(1).normal(0, hiss, len(x))
    return (x * 32767).clip(-32767, 32767).astype(np.int16).tobytes()


def _hear(d, pcm: bytes, names: list[str]) -> list[tuple[str, int, int]]:
    """When each of these words is said: (word, first frame, frame after the last), 100 frames a second."""
    d.set_align_text(" ".join(names))
    d.start_utt()
    d.process_raw(pcm, full_utt=True)
    d.end_utt()
    return [(w.word, w.start_frame, w.end_frame + 1) for w in d.seg() if w.word[0] not in "<["]


def _match(d, audio: np.ndarray, rate: int, said: list[str], front: float, back: float, hiss: float, deeper: float = 1) -> list[tuple] | None:
    """(start, end, sounds) of every spoken word."""
    length, pcm = len(audio) / rate, _pcm(audio, round(rate * deeper), front, back, hiss)  # played slower it's deeper, and longer

    def sec(frame: int) -> float:
        return round(min(length, max(0.0, (frame / 100 - front) * deeper)), 3)

    got = _hear(d, pcm, said)
    if len(got) != len(said):
        return None
    # Once more with every single sound as a "word", to know when the mouth has to change.
    sounds = [d.lookup_word(name).split() for name, _, _ in got]
    flat = [f"+{p}+" for group in sounds for p in group]
    for p in {p for group in sounds for p in group}:
        if d.lookup_word(f"+{p}+") is None:
            d.add_word(f"+{p}+", p, True)
    fine = _hear(d, pcm, flat)
    if len(fine) == len(flat) - 1:  # the last sound can get lost in the silence
        fine.append((flat[-1], fine[-1][2], max(fine[-1][2] + 3, got[-1][2])))
    if len(fine) != len(flat):
        return [(sec(a), sec(b), []) for _, a, b in got]
    out, k = [], 0
    for group in sounds:
        part = fine[k:k + len(group)]
        k += len(group)
        out.append((sec(part[0][1]), sec(part[-1][2]), [[n, sec(a), sec(b)] for n, (_, a, b) in zip(group, part)]))
    return out


def words(audio: np.ndarray, rate: int, text: str) -> list[dict] | None:
    """[{w, s, e, p: [[sound, start, end], ...]}] for each written word, or None if it couldn't be matched."""
    shown = [w for w in re.sub(r"\s+", " ", text.replace("*", "")).strip().split() if spoken(w)]
    if not shown or len(audio) < rate * .15:
        return None
    said, got = [spoken(w) for w in shown], None
    level = _levels(audio, rate)
    loud = np.flatnonzero(level > max(1e-4, .03 * level.max()))
    if not len(loud):
        return None
    first = max(0, loud[0] - 5) * (rate // 100)
    voice = audio[first:(loud[-1] + 6) * (rate // 100)]
    d = _decoder()
    for t in {t for group in said for t in group}:
        if d.lookup_word(t) is None:
            d.add_word(t, _sounds(t), True)
    for way in TRIES:
        try:
            new = _match(d, voice, rate, [t for group in said for t in group], *way)
        except Exception as e:
            log.debug("Matching words failed (%s: %s)", type(e).__name__, e)
            continue
        got = new or got
        if new and any(x[2] for x in new):
            break
    if not got:
        return None
    at = first / rate
    out, k = [], 0
    for w, group in zip(shown, said):
        part = got[k:k + len(group)]
        k += len(group)
        out.append({"w": w, "s": round(part[0][0] + at, 3), "e": round(part[-1][1] + at, 3), "p": [[n, round(x + at, 3), round(y + at, 3)] for q in part for n, x, y in q[2]]})
    return out


def _levels(audio: np.ndarray, rate: int) -> np.ndarray:
    """How loud it is, 100 times a second."""
    hop = rate // 100
    e = np.array([np.sqrt(np.mean(audio[i:i + hop] ** 2)) for i in range(0, len(audio) - hop, hop)])
    return np.convolve(e, np.ones(5) / 5, mode="same")


def split(audio: np.ndarray, rate: int, lines: list[str]) -> tuple[list[tuple[int, int]], list[float]] | None:
    """Where each line starts and ends in one long recording, in samples, and how well each of them fits its text (0 to 1).

    Matches the whole recording at once. When that goes wrong (a laugh, a slip of the tongue), cuts it at its silences."""
    best = None
    for way in (_by_words, _by_pauses):
        pieces = way(audio, rate, lines)
        if pieces:
            marks = [fits(audio[a:b], rate, ln) for (a, b), ln in zip(pieces, lines)]
            log.info("%s: the lines fit %s", way.__name__.strip("_"), " ".join(f"{m:.2f}" for m in marks))
            if not best or sum(m >= GOOD for m in marks) > sum(m >= GOOD for m in best[1]):
                best = pieces, marks
            if min(marks) >= GOOD:
                break
    return best


def _by_words(audio: np.ndarray, rate: int, lines: list[str]) -> list[tuple[int, int]] | None:
    """Cuts at the quietest moment between the last word of a line and the first word of the next."""
    got = words(audio, rate, " ".join(lines))
    if not got:
        return None
    counts = [len([w for w in ln.replace("*", "").split() if spoken(w)]) for ln in lines]
    level, hop = _levels(audio, rate), rate // 100
    cuts, k = [0], 0
    for c in counts[:-1]:
        k += c
        a, b = int(got[k - 1]["e"] * 100) - 8, int(got[k]["s"] * 100) + 8
        a, b = max(0, a), min(len(level) - 1, max(a + 1, b))
        cuts.append((a + int(np.argmin(level[a:b + 1]))) * hop)
    cuts.append(len(audio))
    return list(zip(cuts, cuts[1:]))


def fits(audio: np.ndarray, rate: int, text: str) -> float:
    """How well a recording fits a text, 0 to 1. Sounds that aren't there get squeezed into the shortest time the model allows."""
    got = [p for w in words(audio, rate, text) or [] for p in w["p"]]
    return float(np.mean([b - a > .0315 for _, a, b in got])) if got else 0.0  # the shortest is 3 frames of .01 s


def _by_pauses(audio: np.ndarray, rate: int, lines: list[str]) -> list[tuple[int, int]] | None:
    """Cuts in silences, long ones first, so that every piece is about as long as its line should be."""
    level, hop = _levels(audio, rate), rate // 100
    quiet = level < .07 * np.percentile(level, 92)
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    gaps = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 6 and a > 0 and b < len(level)]
    if len(gaps) < len(lines) - 1:
        return None
    loud = np.flatnonzero(~quiet)
    ends = [(loud[0], loud[0]), *gaps, (loud[-1] + 1, loud[-1] + 1)]
    size = np.array([4 + sum(len(_sounds(w).split()) for x in ln.split() for w in spoken(x)) for ln in lines], float)
    size *= np.cumsum(~quiet)[-1] / size.sum()  # expected length of every line, in 1/100 s
    best = {0: (0.0, [0])}  # which gap the last line ended in -> (how bad, the gaps used so far)
    for i, want in enumerate(size):
        new, last = {}, i == len(lines) - 1
        for k, (bad, used) in best.items():
            for j in range(k + 1, len(ends)):
                if (j == len(ends) - 1) != last:
                    continue
                long = ends[j][0] - ends[k][1]
                cost = bad + ((long - want) / (.22 * want + 20)) ** 2 - (0 if last else 1.5 * min(1.0, (ends[j][1] - ends[j][0]) / 50))
                if j not in new or cost < new[j][0]:
                    new[j] = (cost, [*used, j])
        best = new
    if not best:
        return None
    used = best[len(ends) - 1][1]
    cuts = [0, *[(ends[j][0] + ends[j][1]) // 2 * hop for j in used[1:-1]], len(audio)]
    return list(zip(cuts, cuts[1:]))
