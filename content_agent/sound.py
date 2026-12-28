"""The soundtrack of a 3D skit: voices in a room, real recorded effects, the small noises people make, and music.

Effects are recordings from assets/sounds (all public domain, see LICENSES.md there). The music is written here from a few
plucked, struck and recorded drum sounds, so nobody can claim it. Everything is mixed in stereo and ends at -14 LUFS, the
loudness YouTube, TikTok and Instagram play at.
"""
from __future__ import annotations

import json
import logging
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import ROOT

log = logging.getLogger(__name__)

SR = 44100
SOUNDS = ROOT / "assets" / "sounds"
# What scripts can ask for by name (Script scenes' `sfx`) and which recordings play it: (recording, dB, later by seconds)
EFFECTS = {
    "whoosh": [("whoosh_*", -9, 0)], "swoosh_up": [("whoosh_1", -8, 0)], "pop": [("pop_*", -5, 0)], "ding": [("ding", -10, 0)], "boing": [("boing_*", -10, 0)],
    "record_scratch": [("record_scratch", -3, 0), ("record_scratch", -8, .22)], "cash": [("cash", -7, 0)], "thud": [("thud_*", -4, 0), ("put_1", -9, 0)],
    "tick": [("click_*", -10, 0)], "keyboard": [("typing", -9, 0)], "sparkle": [("chime", -13, 0)], "bonk": [("bonk", -7, 0), ("thud_2", -10, 0)],
    "drumroll": [("drumroll", -9, 0)], "tada": [("tada", -8, 0), ("kit_cymbal_soft", -12, 0)], "alarm": [("ring", -11, 0)], "buzzer": [("buzzer", -13, 0)], "fail": [("trombone", -9, 0)],
    "rimshot": [("kit_tom_mid_soft", -7, 0), ("kit_tom_lo_soft", -7, .16), ("kit_bass_hard", -6, .42), ("kit_splash_soft", -8, .42)],
    "crickets": [("crickets", -14, 0)], "lights_out": [("lights_out", -4, 0)], "squeak": [("squeak", -12, 0)], "power_up": [("power_up", -13, 0)], "typing": [("typing", -9, 0)],
    "boom": [("boom", -8, 0)], "crow": [("crow", -10, 0)], "door": [("door", -9, 0)], "phone": [("ring", -12, 0)], "rewind": [("rewind", -9, 0)],
}
STOPS_MUSIC = {"record_scratch": 1.3, "rewind": 2.4, "crow": 1.2, "crickets": 1.9, "lights_out": 1.0}  # the music drops out for a moment


# ----- raw material -----
@lru_cache(maxsize=128)
def load(name: str) -> np.ndarray:
    """A recording as stereo (2, n), loudest point at 1."""
    if name in MADE:
        x = MADE[name]()
        x = x if x.ndim == 2 else np.stack([x, x])
    else:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(SOUNDS / f"{name}.ogg"), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
        x = np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()
    return x / (np.max(np.abs(x)) or 1)


def _loud(x: np.ndarray) -> float:
    """How loud the loudest twentieth of a second is, in dB. That's what we hear, not the highest peak."""
    n = int(.05 * SR)
    m = np.cumsum(np.concatenate([[0.0], np.pad((x ** 2).mean(0), (0, n))], dtype=np.float64))
    return float(10 * np.log10((m[n:] - m[:-n]).max() / n + 1e-12))


@lru_cache(maxsize=32)
def _versions(pattern: str) -> tuple[tuple[str, float], ...]:
    """The recordings of one sound, and how much louder (dB) each has to be to sound as loud as the others."""
    names = sorted(p.stem for p in SOUNDS.glob(pattern + ".ogg"))
    levels = [_loud(load(n)) for n in names]
    return tuple((n, sum(levels) / len(levels) - x) for n, x in zip(names, levels))


def pick(pattern: str, rng) -> np.ndarray:
    if "*" not in pattern:
        return load(pattern)
    name, more = _versions(pattern)[int(rng.integers(len(_versions(pattern))))]
    return load(name) * 10 ** (more / 20)


def _t(sec):
    return np.arange(int(sec * SR)) / SR


def _filter(x: np.ndarray, low: float = 0, high: float = 0) -> np.ndarray:
    """Keep what's between low and high Hz (soft edges)."""
    n = x.shape[-1]
    size = 1 << math.ceil(math.log2(n + 2048))
    f = np.fft.rfftfreq(size, 1 / SR)
    g = np.ones_like(f)
    if low:
        g *= 1 / np.sqrt(1 + (low / np.maximum(f, 1e-3)) ** 4)
    if high:
        g *= 1 / np.sqrt(1 + (f / high) ** 4)
    return np.fft.irfft(np.fft.rfft(x, size) * g, size)[..., :n].astype(np.float32)


def _typing(sec=1.1, seed=3):
    rng, out = np.random.default_rng(seed), np.zeros((2, int(sec * SR)), np.float32)
    t = .02
    while t < sec - .12:
        k = pick("click_*", rng) * rng.uniform(.35, 1)
        s = np.interp(np.arange(0, k.shape[1] - 1, rng.uniform(.62, .95)), np.arange(k.shape[1]), k[0])
        i = int(t * SR)
        n = min(len(s), out.shape[1] - i)
        p = rng.uniform(.35, .65)
        out[0, i:i + n] += s[:n] * (1 - p)
        out[1, i:i + n] += s[:n] * p
        t += rng.choice([.07, .09, .11, .16, .24], p=[.3, .28, .2, .15, .07])
    return _filter(out, 180, 5200)


def _ring(sec=1.5):
    """An office phone: two warbling tones through a small speaker."""
    t = _t(sec)
    warble = np.where(np.sin(2 * np.pi * 13 * t) > 0, np.sin(2 * np.pi * 1060 * t) + .5 * np.sin(2 * np.pi * 2120 * t), np.sin(2 * np.pi * 850 * t) + .5 * np.sin(2 * np.pi * 1700 * t))
    gate = np.clip(np.minimum(t, .62 - t) * 60, 0, 1) + np.clip(np.minimum(t - .82, 1.44 - t) * 60, 0, 1)
    return _filter(np.tanh(warble * 1.6) * gate, 500, 3800)


def _buzzer():
    t = _t(.55)
    return _filter(np.sign(np.sin(2 * np.pi * 146 * t)) * .6 + np.sign(np.sin(2 * np.pi * 110 * t)) * .6, 90, 2600) * np.clip(np.minimum(t * 90, (.55 - t) * 25), 0, 1)


def _trombone():
    """The sad trombone: four notes going down, the last one wobbling."""
    out, at = np.zeros(int(2.2 * SR), np.float32), 0.0
    for midi, d in ((58, .30), (57, .30), (56, .30), (55, 1.1)):
        t = _t(d)
        vib = (5.5 if d > .5 else 0) * np.clip((t - .12) * 6, 0, 1) * np.sin(2 * np.pi * 5.6 * t)
        f = 440 * 2 ** ((midi - 69) / 12) * 2 ** (vib / 100 - .045 * np.exp(-t * 26) - (.5 * np.clip(t - .75, 0, 1) if d > .5 else 0))
        ph = 2 * np.pi * np.cumsum(f) / SR
        env = np.clip(t * 30, 0, 1) * np.clip((d - t) * 18, 0, 1)
        bright = env * (.75 + .25 * np.sin(2 * np.pi * 5.6 * t) * (d > .5))
        x = sum(np.sin(k * ph) * (bright ** (k * .35)) / k ** 1.05 for k in range(1, 13))
        i = int(at * SR)
        out[i:i + len(x)] += x * env
        at += d + .02
    return _filter(np.tanh(out * .7), 140, 3600)


def _tada():
    out = np.zeros(int(1.6 * SR), np.float32)
    for at, notes, d in ((0, (60, 64, 67), .13), (.17, (60, 64, 67, 72, 76), 1.3)):
        for m in notes:
            t = _t(d)
            ph = 2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t
            x = sum(np.sin(k * ph + k) / k for k in range(1, 9)) * np.clip(t * 70, 0, 1) * np.exp(-t * 2.2) * np.clip((d - t) * 20, 0, 1)
            out[int(at * SR):int(at * SR) + len(x)] += x
    return _filter(out, 180, 5000)


def _crickets(sec=2.0):
    """Nobody says anything. Two crickets do."""
    t, out = _t(sec), np.zeros((2, int(sec * SR)), np.float32)
    for f, off, pan in ((4300, 0, .35), (3850, .37, .7)):
        beat = ((t + off) % .74)
        env = sum(np.exp(-((beat - .05 - k * .043) / .011) ** 2) for k in range(4))
        x = np.sin(2 * np.pi * f * t + .3 * np.sin(2 * np.pi * 31 * t)) * env
        out[0] += x * (1 - pan)
        out[1] += x * pan
    return out * np.clip(np.minimum(t * 20, (sec - t) * 6), 0, 1)


def _lights_out(sec=1.1):
    """The fuse goes: a sharp electric crack, the clunk of the switch, and the hum of everything sinking away."""
    t, rng = _t(sec), np.random.default_rng(5)
    hiss = rng.normal(0, 1, len(t))
    crack = _filter(hiss * np.exp(-t * 95), 1400, 9000) * 1.5 + _filter(hiss * np.exp(-np.maximum(0, t - .045) * 130) * (t > .045), 900, 7000) * .8
    clunk = np.sin(2 * np.pi * (62 * t + 1.6 * (1 - np.exp(-t * 28)))) * np.exp(-t * 17) * 1.3
    ph = 2 * np.pi * np.cumsum(34 + 226 * np.exp(-t * 3.6)) / SR
    hum = _filter((np.sin(ph) + .6 * np.sin(2 * ph) + .45 * np.sin(3 * ph) + .3 * np.sin(5 * ph)) * np.exp(-t * 3.0) * np.clip(t * 60, 0, 1), 60, 2600) * .55
    return crack + clunk + hum


def _squeak():
    """A rubber duck that lands on something: squeezed, and let go again."""
    t = _t(.27)
    f = np.where(t < .12, 880 + 900 * np.sin(np.pi * np.clip(t / .12, 0, 1) * .75), 1420 - 2600 * (t - .12))
    x = np.tanh(2.4 * np.sin(2 * np.pi * np.cumsum(f) / SR)) + .12 * np.random.default_rng(3).normal(0, 1, len(t))
    env = np.clip(t * 110, 0, 1) * np.where(t < .12, 1, .75 * np.exp(-(t - .12) * 13)) * (1 - .8 * np.exp(-((t - .125) / .010) ** 2))
    return _filter(x * env, 500, 6500)


def _jingle():
    """The tag on a collar, when the dog sits down."""
    out, rng = np.zeros(int(.62 * SR), np.float32), np.random.default_rng(21)
    for at, loud in ((0, .8), (.055, 1), (.10, .5), (.165, .75), (.235, .35), (.30, .42), (.385, .2)):
        t, f = _t(.22), float(rng.uniform(3300, 4300))
        x = sum(np.sin(2 * np.pi * f * r * t + float(rng.uniform(0, 6))) * np.exp(-t * (24 + 16 * k)) / (1 + .6 * k) for k, r in enumerate((1, 1.58, 2.24)))
        i = int(at * SR)
        out[i:i + len(x)] += (loud * x * np.clip(t * 3000, 0, 1))[:len(out) - i]
    return _filter(out, 1500, 11000)


def _clatter():
    """A pile of plates that's put down much too hard."""
    out, rng = np.zeros(int(.95 * SR), np.float32), np.random.default_rng(8)
    for at, loud in ((0, 1), (.035, .55), (.082, .75), (.128, .40), (.19, .55), (.245, .28), (.33, .34), (.42, .17), (.47, .12)):
        t, f = _t(.40), float(rng.uniform(1700, 2700))
        x = sum(np.sin(2 * np.pi * f * r * t + float(rng.uniform(0, 6))) * np.exp(-t * (17 + 13 * k)) / (1 + .55 * k) for k, r in enumerate((1, 1.47, 2.09, 2.56, 3.39)))
        x = x + rng.normal(0, 1, len(t)) * np.exp(-t * 420) * 1.6
        i = int(at * SR)
        out[i:i + len(x)] += (loud * x * np.clip(t * 2500, 0, 1))[:len(out) - i]
    return _filter(np.tanh(out * .55), 700, 8500)


def _power_up(sec=.9):
    t = _t(sec)
    ph = 2 * np.pi * np.cumsum(180 + 900 * (t / sec) ** 1.6) / SR
    return _filter((np.sin(ph) + .3 * np.sin(2 * ph)) * np.clip(t * 12, 0, 1) * np.clip((sec - t) * 9, 0, 1) * (.4 + .6 * t / sec), 120, 4200)


# what hands and faces do (studio/director.py `_noises`)
def _slap():
    """A hand on a forehead."""
    t, n = _t(.24), np.random.default_rng(31).normal(0, 1, int(.24 * SR))
    body = np.sin(2 * np.pi * (165 * t + .5 * (1 - np.exp(-t * 60)))) * np.exp(-t * 34) * .65
    return np.tanh((_filter(n * np.exp(-t * 230), 1000, 7000) * 1.7 + _filter(n * np.exp(-t * 62), 380, 1900) * .9 + body) * 1.5) * np.clip(t * 4000, 0, 1)


def _clank():
    """A robot's hand on its own screen."""
    t, n = _t(.42), np.random.default_rng(32).normal(0, 1, int(.42 * SR))
    ring = sum(np.sin(2 * np.pi * f * t + f) * np.exp(-t * d) * g for f, d, g in ((412, 20, .7), (934, 16, .8), (1487, 19, .6), (2371, 24, .45), (3590, 33, .3)))
    return np.tanh(ring * .8 + _filter(n * np.exp(-t * 260), 900, 7500) * 1.3) * np.clip(t * 4000, 0, 1)


def _plip():
    """One drop: sweat or a tear."""
    t = _t(.16)
    return np.sin(2 * np.pi * np.cumsum(620 + 1150 * np.clip(t / .07, 0, 1) ** 1.6) / SR) * np.clip(t * 350, 0, 1) * np.exp(-t * 34)


# what a see-through machine sounds like (studio/director.py `_running` picks them)
def _zap():
    """A spark jumps: a hard tick and some angry buzzing."""
    t, rng = _t(.26), np.random.default_rng(9)
    n = rng.normal(0, 1, len(t))
    on = np.repeat(rng.random(len(t) // 240 + 1) > .35, 240)[:len(t)]
    arc = (np.sign(np.sin(2 * np.pi * 118 * t)) * .45 + n * .8) * on * np.exp(-t * 15)
    return _filter(n * np.exp(-t * 650), 1500, 9000) * 1.4 + _filter(arc, 600, 6000) * 1.3


def _bang():
    """Something goes off inside a metal box: a short hard knock with a low push behind it."""
    t, rng = _t(.6), np.random.default_rng(12)
    n = rng.normal(0, 1, len(t))
    low = np.sin(2 * np.pi * (52 * t + 2.0 * (1 - np.exp(-t * 24)))) * np.exp(-t * 11) * .75
    wall = sum(np.sin(2 * np.pi * f * t + f) * np.exp(-t * d) * g for f, d, g in ((214, 17, .75), (377, 24, .5), (816, 38, .28)))  # what a phone speaker can play
    return np.tanh((low + wall + _filter(n * np.exp(-t * 20), 250, 2600) * 2.2 + _filter(n * np.exp(-t * 240), 900, 7500) * .8) * 1.3)


def _knock():
    """A metal part that turns around at the end of its way: soft and oily, no clang."""
    t = _t(.17)
    x = sum(np.sin(2 * np.pi * f * t) * np.exp(-t * d) * g for f, d, g in ((168, 36, 1), (421, 58, .5), (905, 85, .3), (1620, 120, .16)))
    return x * np.clip(t * 900, 0, 1) + _filter(np.random.default_rng(15).normal(0, 1, len(t)) * np.exp(-t * 190), 1200, 6000) * .5


def _rush():
    """Air, steam or smoke on its way through a pipe."""
    t, rng = _t(1.5), np.random.default_rng(13)
    n = rng.normal(0, 1, (2, len(t))).astype(np.float32)
    swell = np.clip(t / .16, 0, 1) * np.exp(-np.maximum(0, t - .40) * 2.4) * np.clip((1.5 - t) * 8, 0, 1)
    return (_filter(n, 380, 2300) * (.7 + .3 * np.sin(2 * np.pi * 1.1 * t)) + _filter(n, 2600, 7800) * .55 * swell) * swell


def _gurgle():
    """Water on its way: lots of little bubbles in a stream."""
    long, rng = 1.5, np.random.default_rng(14)
    out, at = np.zeros((2, int(long * SR)), np.float32), .02
    while at < long - .25:
        t, f, side = _t(.10), float(rng.uniform(330, 1050)), float(rng.uniform(.25, .75))
        b = np.sin(2 * np.pi * (f * t + f * 2.6 * t ** 2)) * np.exp(-t * float(rng.uniform(32, 60))) * np.clip(t * 500, 0, 1) * float(rng.uniform(.3, 1))
        i = int(at * SR)
        out[0, i:i + len(b)] += b * (1 - side)
        out[1, i:i + len(b)] += b * side
        at += float(rng.exponential(.042))
    t = _t(long)[:out.shape[1]]
    out += _filter(rng.normal(0, 1, out.shape).astype(np.float32), 450, 2600) * .07
    return out * np.clip(t * 12, 0, 1) * np.clip((long - t) * 3.5, 0, 1)


def _current():
    """Electricity in a wire: a hum with a little crackle."""
    t, rng = _t(1.3), np.random.default_rng(16)
    hum = sum(np.sin(2 * np.pi * 120 * k * t + k * k) / k for k in (1, 2, 3, 4, 6, 9)) * (1 + .22 * np.sin(2 * np.pi * 6.7 * t))
    spit = _filter(rng.normal(0, 1, len(t)) * (np.repeat(rng.random(len(t) // 160 + 1) > .93, 160)[:len(t)]), 2200, 9000) * .9
    return (_filter(hum.astype(np.float32), 100, 2600) * .6 + spit) * np.clip(t * 14, 0, 1) * np.clip((1.3 - t) * 4, 0, 1)


MADE = {"slap": _slap, "clank": _clank, "plip": _plip, "zap": _zap, "bang": _bang, "knock": _knock, "rush": _rush, "gurgle": _gurgle, "current": _current,
        "crickets": _crickets, "squeak": _squeak, "jingle": _jingle, "clatter": _clatter, "lights_out": _lights_out, "power_up": _power_up, "typing": _typing, "ring": _ring, "buzzer": _buzzer, "trombone": _trombone, "tada": _tada}


@lru_cache(maxsize=4)
def _room(kind: str) -> np.ndarray:
    """How a place answers: a few early echoes and a short tail, different left and right."""
    length, tail, high = {"callcenter": (.42, .11, 4200), "office": (.45, .12, 4500), "home": (.30, .075, 3400), "kitchen": (.40, .10, 4800), "store": (.8, .20, 4200), "street": (.25, .05, 5000)}.get(kind, (.4, .1, 4200))
    rng, t = np.random.default_rng(11), _t(length)
    ir = rng.standard_normal((2, len(t))) * np.exp(-t / tail) * np.clip((t - .004) * 200, 0, 1) * .16
    for at, g in ((.007, .5), (.0113, .38), (.0171, .30), (.0236, .22)):
        for side in (0, 1):
            ir[side, int((at + side * .0013) * SR)] += g * (1 if side == 0 else .85)
    ir = _filter(ir, 220, high)
    return ir / np.sqrt(np.sum(ir ** 2, axis=1, keepdims=True))


class Mix:
    def __init__(self, seconds: float):
        self.n = int(seconds * SR)
        self.dry, self.wet = np.zeros((2, self.n), np.float32), np.zeros((2, self.n), np.float32)

    def add(self, x: np.ndarray, at: float, db: float = 0, pan: float = 0.0, room: float = 0.0):
        """pan: -1 left .. 1 right; room: how much of it goes into the room's echo."""
        x = np.stack([x, x]) if x.ndim == 1 else x
        i = int(at * SR)
        if i < 0:
            x, i = x[:, -i:], 0
        k = min(x.shape[1], self.n - i)
        if k <= 0:
            return
        g = 10 ** (db / 20)
        lr = np.array([[math.cos((pan + 1) * math.pi / 4)], [math.sin((pan + 1) * math.pi / 4)]], np.float32) * math.sqrt(2) * g
        self.dry[:, i:i + k] += x[:, :k] * lr
        if room:
            self.wet[:, i:i + k] += x[:, :k] * lr * room

    def out(self, room: np.ndarray | None) -> np.ndarray:
        if room is None:
            return self.dry
        size = 1 << math.ceil(math.log2(self.n + room.shape[1]))
        w = np.fft.irfft(np.fft.rfft(self.wet, size) * np.fft.rfft(room, size), size)[:, :self.n]
        return self.dry + w.astype(np.float32)


# ----- the place -----
def air(kind: str, seconds: float, seed: int = 1) -> np.ndarray:
    """What a room sounds like when nobody speaks. You only notice it when it's missing."""
    rng, n = np.random.default_rng(seed), int(seconds * SR)
    m = Mix(seconds)
    hum = _filter(rng.standard_normal((2, n)).astype(np.float32), 60, 420 if kind != "street" else 900)
    m.add(hum / np.std(hum) * 10 ** ((-49 if kind in ("home", "kitchen") else -46) / 20), 0)
    hiss = _filter(rng.standard_normal((2, n)).astype(np.float32), 900, 3500)
    m.add(hiss / np.std(hiss) * 10 ** (-60 / 20), 0)
    if kind == "machine":  # it runs: a soft purr, far below the voice
        x, beat = _t(seconds)[:n], 1 + .35 * np.sin(2 * np.pi * 8.7 * _t(seconds)[:n])
        purr = sum(np.sin(2 * np.pi * 84 * k * x + k * k) / k for k in range(1, 8)) * beat
        puff = _filter(rng.standard_normal(n).astype(np.float32), 350, 1700) * np.clip(beat - .75, 0, 1)
        m.add((purr / np.std(purr) + .45 * puff / np.std(puff)).astype(np.float32) * 10 ** (-37 / 20), 0, 0, 0, .3)
    t = rng.uniform(.4, 1.2)
    while kind in ("callcenter", "office") and t < seconds:  # someone else is working somewhere behind
        what = rng.choice(["typing", "typing", "put", "ring", "step"], p=[.42, .2, .16, .10 if kind == "callcenter" else 0, .12 if kind == "callcenter" else .22])
        x = {"typing": lambda: _typing(rng.uniform(.6, 1.6), int(rng.integers(1000))), "put": lambda: pick("put_*", rng), "ring": lambda: load("ring") * .7, "step": lambda: pick("step_hard_*", rng)}[what]()
        m.add(_filter(x, 200, 2100), t, -35 if what != "ring" else -41, rng.uniform(-.8, .8), 2.2)
        t += rng.uniform(.9, 2.4)
    if kind == "kitchen":  # the fridge, low and far away
        x = _t(seconds)[:n]
        purr = sum(np.sin(2 * np.pi * 60 * k * x + k) / k for k in range(1, 7)) * (1 + .12 * np.sin(2 * np.pi * .7 * x))
        m.add((purr / np.std(purr)).astype(np.float32) * 10 ** (-47 / 20), 0, 0, -.4, .4)
    while kind == "home" and t < seconds:  # a fire and a clock
        c = np.exp(-_t(.02) / rng.uniform(.001, .004)) * rng.standard_normal(int(.02 * SR))
        m.add(_filter(c.astype(np.float32), 700, 6000), t, -36 + rng.uniform(-8, 3), -.5 + rng.uniform(-.2, .2), .8)
        t += rng.exponential(.16)
    return m.out(_room(kind))


# ----- music -----
def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


@lru_cache(maxsize=256)
def _pluck(midi: int, sec: float, soft: float) -> np.ndarray:
    """A plucked string (Karplus-Strong), with a wooden body."""
    f = _hz(midi)
    p = max(8, int(SR / f - .5))
    rng = np.random.default_rng(midi)
    buf = rng.uniform(-1, 1, p)
    for _ in range(int(1 + soft * 5)):
        buf = .5 * (buf + np.roll(buf, 1))
    rows, keep = [], .5 ** (1 / max(1, sec * .30 * f))
    for _ in range(int(sec * f) + 1):
        rows.append(buf)
        buf = keep * (.5 * buf + .5 * np.roll(buf, 1))
    x = np.concatenate(rows)
    x = np.interp(np.arange(0, len(x) - 1, (p + .5) / (SR / f)), np.arange(len(x)), x)
    x = _filter(x, 60, 3800) + .5 * _filter(x, 180, 420)
    x *= np.clip((len(x) - np.arange(len(x))) / (SR * .03), 0, 1)
    return (x / np.max(np.abs(x))).astype(np.float32)


@lru_cache(maxsize=256)
def _bar(midi: int, sec: float) -> np.ndarray:
    """A wooden bar hit with a soft mallet (marimba)."""
    t, f = _t(sec), _hz(midi)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t * 7.5) + .32 * np.sin(2 * np.pi * f * 3.93 * t) * np.exp(-t * 26) + .10 * np.sin(2 * np.pi * f * 9.4 * t) * np.exp(-t * 60)
    knock = np.random.default_rng(1).standard_normal(len(t)) * np.exp(-t * 420) * .12
    return ((x + knock) * np.clip(t * 900, 0, 1)).astype(np.float32)


@lru_cache(maxsize=256)
def _reed(midi: int, sec: float) -> np.ndarray:
    """Something between a clarinet and a bassoon, for the cheeky answers."""
    t, f = _t(sec), _hz(midi)
    vib = 1 + .004 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - .15) * 5, 0, 1)
    ph = 2 * np.pi * np.cumsum(f * vib) / SR
    x = np.sin(ph) + .10 * np.sin(2 * ph) + .42 * np.sin(3 * ph) + .06 * np.sin(4 * ph) + .22 * np.sin(5 * ph) + .09 * np.sin(7 * ph)
    return (x * np.clip(t * 45, 0, 1) * np.clip((sec - t) * 28, 0, 1) * .5).astype(np.float32)


@lru_cache(maxsize=256)
def _keys(midi: int, sec: float) -> np.ndarray:
    """A warm electric piano."""
    t, f = _t(sec), _hz(midi)
    x = np.sin(2 * np.pi * f * t + 1.1 * np.exp(-t * 5) * np.sin(2 * np.pi * f * t)) + .15 * np.exp(-t * 9) * np.sin(2 * np.pi * f * 7 * t)
    return (x * np.exp(-t * 1.6) * np.clip(t * 300, 0, 1) * np.clip((sec - t) * 12, 0, 1)).astype(np.float32)


STYLES = {  # beats per minute, swing, chords as (bass note, chord notes), key centre is moved per video
    "funny": (108, .16, [(48, (63, 67)), (43, (62, 65)), (48, (63, 67)), (44, (60, 63)), (41, (60, 65)), (48, (63, 67)), (43, (59, 65)), (48, (60, 63))]),
    "chill": (84, .12, [(45, (60, 64, 67)), (50, (60, 65, 69)), (43, (59, 65, 69)), (48, (59, 64, 67))]),
    "hype": (124, 0, [(45, (60, 64, 69)), (41, (60, 65, 69)), (48, (60, 64, 67)), (43, (59, 62, 67))]),
    "inspiring": (100, 0, [(48, (60, 64, 67)), (43, (59, 62, 67)), (45, (60, 64, 69)), (41, (60, 65, 69))]),
    "dramatic": (92, 0, [(38, (62, 65, 69)), (38, (62, 65, 69)), (34, (62, 65, 70)), (36, (60, 64, 67))]),
}
MOTIFS = [[(0, 0), (.5, 1), (1, 2), (2, 1)], [(0, 2), (1, 1), (1.5, 0), (2.5, 2)], [(0, 0), (.5, 0), (1, 1), (2, 2), (2.5, 1)], [(1, 2), (1.5, 1), (2, 0), (3, 1)]]


def music(mood: str, seconds: float, seed: int = 0, end_hit: float | None = None, hush: float | None = None) -> np.ndarray:
    """A small band that never plays the same thing twice. end_hit: the moment the last note lands; hush: when they stop to wait for it."""
    bpm, swing, chords = STYLES.get(mood, STYLES["funny"])
    rng = np.random.default_rng(seed)
    key, bpm = int(rng.integers(-3, 4)), bpm * rng.uniform(.96, 1.04)
    beat = 60 / bpm
    m, end = Mix(seconds), (end_hit if end_hit else seconds - .2)
    motifs = [MOTIFS[i] for i in rng.permutation(len(MOTIFS))[:2]]

    def at(b):  # swung beats
        whole = math.floor(b * 2) / 2
        return (b + (swing if (whole * 2) % 2 == 1 else 0)) * beat

    bars = int(end / (4 * beat)) + 1
    for bar in range(bars):
        root, notes = chords[bar % len(chords)]
        b0, last = bar * 4, bar % 8 == 7

        def put(x, b, db, pan=0.0, room=.25):
            t = at(b0 + b)
            if t < min(end - .12, hush or end):
                m.add(x, t, db, pan, room)

        up = [n + key for n in notes]
        if mood == "funny":
            for b, off in ((0, 0), (1, 7 if bar % 2 else 0), (2, 0), (3, 7), (3.5, 6 if last else 7)):
                if (b, bar % 2) != (1, 0) and (b != 3.5 or last or rng.random() < .3):
                    put(_pluck(root + key + off - (12 if off == 7 and root > 45 else 0), .5, .8), b, -13, -.12)
            for b in (1, 3) if bar % 4 != 3 else (1, 2.5, 3):
                for n in up:
                    put(_pluck(n, .28, .35), b, -22, .35)
                put(pick("snap_*", rng), b, -24, .25, .5)
            phrase = motifs[(bar // 2) % 2]
            if bar % 4 in (1, 3) or bar >= 4:
                scale = sorted(up) + [up[0] + 12]
                for b, step in phrase:
                    n = scale[step % len(scale)] + 12
                    put(_bar(n, .5), b, -19, .15) if bar % 8 < 6 else put(_reed(n - 12, .20), b, -23, -.25)
            for b in (0, 1, 2, 3, .5, 2.5):
                put(load("kit_cymbal_pedal"), b, -35 if b % 1 else -31, .4)
            if last:
                put(load("kit_tom_lo_soft"), 3, -24, -.3)
        elif mood in ("hype", "inspiring"):
            for b in range(4):
                if mood == "hype" or bar >= 2:
                    put(load("kit_bass_hard" if mood == "hype" else "kit_bass_soft"), b if mood == "hype" else (0, 2, 2.5, 3.5)[b], -17)
                if b % 2 and bar >= 1:
                    put(load("kit_snare_soft"), b, -20, .05, .5)
                    put(pick("snap_*", rng), b, -22, -.2, .6)
                put(load("kit_cymbal_closed"), b + .5, -28, .35)
            for i in range(8):
                put(_pluck(root + key - (0 if root > 40 else -12), .34, .5), i / 2, -18 - (i % 2) * 2, -.05, .1)
                put(_pluck(up[(i * (2 if bar % 2 else 1)) % len(up)] + 12, .35, .1), i / 2, -23, .4 if i % 2 else -.4, .5)
            for n in up:
                put(_keys(n, 3.6 * beat), 0, -27, .1, .6)
        elif mood == "chill":
            for n in up:
                put(_keys(n, 3.4 * beat), 0, -23, .15, .5)
                put(_keys(n, 1.2 * beat), 2.5, -26, -.15, .5)
            for b in (0, 1.5, 2.75):
                put(_pluck(root + key, .7, 1), b, -16, 0, .1)
            put(load("kit_bass_soft"), 0, -18)
            put(load("kit_bass_soft"), 2.5, -20)
            for b in (1, 3):
                put(pick("snap_*", rng), b, -22, .1, .7)
            for b in np.arange(0, 4, .5):
                put(load("kit_cymbal_closed"), float(b), -33 - (b % 1) * 6, .3)
        else:  # dramatic
            for i in range(8):
                put(_pluck(root + key, .4, 1), i / 2, -16 - (i % 2) * 3, -.1, .4)
                put(_pluck(up[i % 3], .35, .6), i / 2, -24, .3, .5)
            put(load("kit_bass_hard"), 0, -15, 0, .8)
            if bar % 4 == 3:
                put(load("kit_tom_lo_soft"), 3, -17, -.2, .8)
                put(load("kit_tom_mid_soft"), 3.5, -18, .2, .8)
    root, notes = chords[0]
    if end_hit is None or end_hit < seconds - .1:  # a button at the end: "bom."
        for n, db, x in ((root + key, -11, _pluck(root + key, .9, .8)), (root + key + 12, -17, _pluck(root + key + 12, .7, .5)), *((n + key, -20, _bar(n + key + 12, .8)) for n in notes)):
            m.add(x, end, db, 0, .4)
        m.add(load("kit_bass_soft"), end, -17)
    return m.out(_room("office"))


# ----- all together -----
def _duck(track: np.ndarray, voice: np.ndarray, amount: float = .62) -> np.ndarray:
    """Turn the track down while someone talks, and back up quickly after."""
    hop = 441
    e = np.abs(voice).max(0)
    e = e[:len(e) // hop * hop].reshape(-1, hop).max(1)
    goal, g, out = np.where(e > .03, 1.0, 0.0), 0.0, np.empty(len(e))
    for i, x in enumerate(goal):
        g += (x - g) * (.25 if x > g else .035)
        out[i] = g
    gain = 1 - amount * np.interp(np.arange(track.shape[1]) / hop, np.arange(len(out)), out)
    return track * gain.astype(np.float32)


def _evened(lines: list[np.ndarray], rate: int) -> list[np.ndarray]:
    """Every line about equally loud. Shouting stays a touch louder and a dry line a touch quieter, but the punchline is never
    lost on a phone speaker."""
    def level(x):
        q = _filter(x, 250 * SR / rate, 8000 * SR / rate)
        n = max(1, len(q) // (rate // 20))
        p = np.sort([float(np.mean(b ** 2)) for b in np.array_split(q, n)])[::-1] if len(q) else np.zeros(1)
        return 10 * math.log10(max(1e-9, float(np.mean(p[:max(1, len(p) // 2)]))))  # the half where someone speaks

    levels = [level(x) for x in lines]
    middle = float(np.median(levels)) if levels else 0
    return [x * 10 ** ((middle + max(-1.2, min(1.2, .3 * (q - middle))) - q) / 20) for x, q in zip(lines, levels)]


def build(voices: list[tuple[float, np.ndarray, float, str]], scenes: list[dict], cues: list[tuple[float, str]], foley: list[tuple[float, str, float, float]],
          mood: str, seconds: float, out: Path, voice_rate: int = 24000, music_db: float = 0.0, seed: int = 0, song: Path | None = None, ending: tuple[float, bool] | None = None) -> Path:
    """voices: (start, sound, pan, place); scenes: {start, end, place}; cues: (time, effect name); foley: (time, recording, dB, pan).
    A place of "" is a voiceover: no room around it. song: play this instead of music made here. ending: when the music's last note
    comes, and whether the band is silent from the last word until then (default: right after the last word). Writes a finished stereo wav."""
    rng = np.random.default_rng(seed)
    talk: dict[str, Mix] = {}
    for (start, _, pan, place), x in zip(voices, _evened([v[1] for v in voices], voice_rate)):
        x = np.interp(np.arange(0, len(x) - 1, voice_rate / SR), np.arange(len(x)), x).astype(np.float32)
        x = _filter(x, 85, 11000)
        x += .30 * _filter(x, 2600, 6500)  # a little more presence, so words cut through phone speakers
        talk.setdefault(place, Mix(seconds)).add(x, start, 0, pan * .22, .30 if place else 0)
    voice = sum((m.out(_room(place) if place else None) for place, m in talk.items()), np.zeros((2, int(seconds * SR)), np.float32))
    rest, k = Mix(seconds), 0
    while k < len(scenes):  # one stretch of room tone for scenes in the same place that follow each other
        j = k
        while j + 1 < len(scenes) and scenes[j + 1]["place"] == scenes[k]["place"]:
            j += 1
        a, b = scenes[k]["start"], scenes[j]["end"]
        if scenes[k]["place"]:
            x = air(scenes[k]["place"], b - a + .06, seed + k)
            rest.add(x * np.clip(np.minimum(np.arange(x.shape[1]), x.shape[1] - np.arange(x.shape[1])) / (SR * .03), 0, 1), a)
        k = j + 1
    stops = []
    for at, name in cues:
        for rec, db, later in EFFECTS.get(name, []):
            rest.add(pick(rec, rng), at + later, db, rng.uniform(-.25, .25), .22)
        if name in STOPS_MUSIC:
            stops.append((at, at + STOPS_MUSIC[name]))
    for at, rec, db, pan in foley:
        rest.add(pick(rec, rng), at, db, pan, .5)
    last = max((s + len(x) / voice_rate for s, x, _, _ in voices), default=seconds)
    hit, wait = ending if ending and ending[0] > last + .3 else (last + .10, False)
    tune = _song(song, seconds) if song else music(mood, seconds, seed, end_hit=min(seconds - .35, hit), hush=last + .02 if wait else None)
    for a, b in stops:
        i, j, ramp = int(a * SR), int(b * SR), int(.25 * SR)
        gate = np.ones(tune.shape[1], np.float32)
        gate[i:j] = 0
        gate[j:j + ramp] = np.linspace(0, 1, len(gate[j:j + ramp]))
        tune = tune * gate
    full = voice + _duck(rest.out(_room(next((s["place"] for s in scenes if s["place"]), "office"))), voice, .28) + _duck(tune, voice, .58) * 10 ** (music_db / 20)
    full[:, -int(.3 * SR):] *= np.linspace(1, 0, int(.3 * SR), dtype=np.float32) ** .7  # the last note fades instead of being cut off
    raw = out.with_suffix(".raw.wav")
    _write(raw, full)
    master(raw, out)
    raw.unlink()
    return out


def _song(path: Path, seconds: float) -> np.ndarray:
    """A song file, repeated if it's too short, as loud as the music we make."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", str(path), "-t", f"{seconds:.2f}", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()
    x *= 10 ** (-25 / 20) / max(1e-4, float(np.sqrt(np.mean(x ** 2))))
    x[:, -int(.6 * SR):] *= np.linspace(1, 0, min(x.shape[1], int(.6 * SR)))
    return np.pad(x, ((0, 0), (0, max(0, int(seconds * SR) - x.shape[1]))))[:, :int(seconds * SR)]


def _write(path: Path, x: np.ndarray) -> None:
    import soundfile as sf

    peak = float(np.max(np.abs(x))) or 1.0
    sf.write(path, (x / max(1.0, peak / .98)).T, SR, subtype="PCM_24")


def master(src: Path, out: Path, loud: float = -14.0) -> None:
    """Glue it together gently and bring it to -14 LUFS without clipping, measured first and corrected second."""
    glue = "acompressor=threshold=-20dB:ratio=1.8:attack=18:release=180:makeup=1"
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af", f"{glue},loudnorm=I={loud}:TP=-1.2:LRA=9:print_format=json", "-f", "null", "-"], capture_output=True, text=True)
    m = json.loads(r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1])
    gain = loud - float(m["input_i"])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", f"{glue},volume={gain:.2f}dB,alimiter=limit=0.80:attack=3:release=60:level=false", "-ar", str(SR), str(out)], check=True)


def loudness(path: Path) -> dict:
    """{lufs, peak} of a finished file."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    tail = r[r.rindex("Summary"):]
    return {"lufs": float(tail.split("I:")[1].split("LUFS")[0]), "peak": float(tail.split("Peak:")[1].split("dBFS")[0])}
