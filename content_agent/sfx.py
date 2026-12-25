"""Sound effects and background music, synthesized from scratch (no samples, no licenses needed).

The top Shorts almost all use sound effects and a music bed, so every video gets:
- automatic effects tied to what's on screen (a whoosh when the place changes, pops as things appear, a cash
  register for money, a boing when someone starts laughing...), plus any the script asks for by name;
- a music loop that matches the script's music_mood, mixed under the voice and ducked while people talk.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

SR = 44100
NAMES = ["whoosh", "pop", "ding", "boing", "record_scratch", "cash", "fail", "thud", "tick", "keyboard", "sparkle",
         "buzzer", "tada", "drumroll", "swoosh_up", "bonk", "rimshot", "alarm"]


def _t(sec: float) -> np.ndarray:
    return np.arange(int(sec * SR)) / SR


def _env(n: int, a: float = 0.005, r: float = 0.1) -> np.ndarray:
    t = np.arange(n) / SR
    att = np.clip(t / max(a, 1e-4), 0, 1)
    return att * np.exp(-t / max(r, 1e-4))


def _noise(sec: float, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(int(sec * SR)).astype(np.float32)


def _lowpass(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    return np.convolve(x, np.ones(k) / k, mode="same")


def _tone(freq, sec: float, shape: str = "sine") -> np.ndarray:
    t = _t(sec)
    f = np.broadcast_to(np.asarray(freq, dtype=float), t.shape) if np.ndim(freq) else np.full(t.shape, float(freq))
    ph = 2 * np.pi * np.cumsum(f) / SR
    if shape == "square":
        return np.sign(np.sin(ph)) * 0.6
    if shape == "saw":
        return 2 * ((ph / (2 * np.pi)) % 1) - 1
    if shape == "tri":
        return 2 * np.abs(2 * ((ph / (2 * np.pi)) % 1) - 1) - 1
    return np.sin(ph)


def effect(name: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if name == "whoosh":
        d = 0.45
        n = _noise(d, rng)
        sweep = np.sin(np.linspace(0, np.pi, len(n)))
        x = _lowpass(n, 6) * sweep ** 2 * 0.35
    elif name == "swoosh_up":
        d = 0.5
        x = _lowpass(_noise(d, rng), 4) * np.linspace(0, 1, int(d * SR)) ** 2 * 0.3
        x += _tone(np.linspace(300, 1400, int(d * SR)), d) * np.linspace(0, 1, int(d * SR)) * 0.15
    elif name == "pop":
        d = 0.09
        x = _tone(np.linspace(900, 350, int(d * SR)), d) * _env(int(d * SR), 0.001, 0.025) * 0.7
    elif name == "ding":
        d = 1.2
        x = sum(_tone(f, d) * a for f, a in ((1568, 1), (3136, .35), (4704, .15))) * _env(int(d * SR), .002, .35) * 0.35
    elif name == "sparkle":
        d = 0.8
        x = np.zeros(int(d * SR))
        for k, f in enumerate((2093, 2637, 3136, 4186)):
            s = int(k * 0.07 * SR)
            y = _tone(f, d - k * 0.07) * _env(int((d - k * 0.07) * SR), .001, .12) * 0.18
            x[s:s + len(y)] += y
    elif name == "boing":
        d = 0.6
        t = _t(d)
        x = _tone(220 + 160 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 3), d, "tri") * _env(len(t), .003, .25) * 0.5
    elif name == "record_scratch":
        d = 0.55
        t = _t(d)
        f = 300 + 900 * np.abs(np.sin(2 * np.pi * 3.2 * t))
        x = (_tone(f, d, "saw") * 0.2 + _lowpass(_noise(d, rng), 3) * 0.25) * _env(len(t), .002, .3)
    elif name == "cash":
        d = 1.0
        x = np.zeros(int(d * SR))
        click = _lowpass(_noise(0.04, rng), 2) * _env(int(0.04 * SR), .0005, .01) * 0.6
        x[:len(click)] += click
        x[int(.08 * SR):int(.08 * SR) + len(click)] += click
        bell = sum(_tone(f, .9) * a for f, a in ((2637, 1), (3951, .5), (5274, .2))) * _env(int(.9 * SR), .002, .25) * 0.35
        x[int(.1 * SR):int(.1 * SR) + len(bell)] += bell
    elif name == "fail":  # sad trombone, wah wah wah waaah
        parts = []
        for f0, dur in ((311, .32), (294, .32), (277, .32), (262, .9)):
            t = _t(dur)
            f = f0 * (1 + 0.012 * np.sin(2 * np.pi * 6 * t) * (dur > .5))
            parts.append(_lowpass(_tone(f, dur, "saw"), 12) * _env(len(t), .03, dur * .9) * 0.35)
        x = np.concatenate(parts)
    elif name == "thud":
        d = 0.35
        x = _tone(np.linspace(120, 45, int(d * SR)), d) * _env(int(d * SR), .001, .09) * 0.9
        x += _lowpass(_noise(d, rng), 20) * _env(int(d * SR), .001, .03) * 0.5
    elif name == "bonk":
        d = 0.3
        x = (_tone(520, d, "tri") * 0.5 + _tone(780, d) * 0.3) * _env(int(d * SR), .001, .06)
    elif name == "tick":
        d = 0.03
        x = _tone(2500, d) * _env(int(d * SR), .0005, .006) * 0.4
    elif name == "keyboard":
        d = 1.2
        x = np.zeros(int(d * SR))
        k = 0.0
        while k < d - 0.05:
            c = _lowpass(_noise(0.025, rng), 2) * _env(int(.025 * SR), .0005, .006) * 0.35
            s = int(k * SR)
            x[s:s + len(c)] += c
            k += rng.uniform(0.06, 0.13)
    elif name == "buzzer":
        d = 0.6
        x = _lowpass(_tone(110, d, "square"), 3) * _env(int(d * SR), .005, .5) * 0.35
    elif name == "tada":
        d = 1.1
        x = np.zeros(int(d * SR))
        for k, f in enumerate((523, 659, 784, 1047)):
            s = int(k * 0.06 * SR)
            y = (_tone(f, d - k * .06, "saw") * .3 + _tone(f, d - k * .06) * .7) * _env(int((d - k * .06) * SR), .01, .4) * 0.18
            x[s:s + len(y)] += _lowpass(y, 4)
    elif name == "drumroll":
        d = 1.4
        x = np.zeros(int(d * SR))
        k = 0.0
        while k < d - 0.05:
            h = _lowpass(_noise(0.05, rng), 3) * _env(int(.05 * SR), .001, .02) * (0.15 + 0.25 * k / d)
            s = int(k * SR)
            x[s:s + len(h)] += h
            k += 0.045
    elif name == "rimshot":
        x = np.concatenate([effect("thud", seed)[: int(.12 * SR)], effect("thud", seed)[: int(.12 * SR)] * .8,
                            effect("bonk", seed)])
    elif name == "alarm":
        d = 1.2
        t = _t(d)
        x = _tone(np.where((t * 4) % 1 < .5, 880, 660), d, "square") * 0.18 * _env(len(t), .01, 1.0)
    else:
        return np.zeros(1, dtype=np.float32)
    return np.asarray(x, dtype=np.float32)


# ---------- automatic effects from the visuals ----------

LEVEL = {"tick": 0.3, "keyboard": 0.45, "whoosh": 0.5, "pop": 0.55, "thud": 0.7, "alarm": 0.45, "buzzer": 0.55}
MOOD_SFX = {"shocked": "record_scratch", "angry": "thud", "crying": "fail", "laughing": "boing", "panicking": "alarm",
            "smug": "sparkle", "sweating": "tick", "happy": "", "thinking": "", "sleeping": ""}
MONEY = ("💸", "💰", "💵", "🤑", "💳", "🏦")


def _money(v) -> set[str]:
    """The money symbols on screen."""
    return {e for e in MONEY if e in (v.icon or "") + (v.number or "") + v.headline} | ({"$"} & set(v.number or ""))


def cues_for_scene(scene, start: float, seconds: float, before=None) -> list[tuple[float, str]]:
    """[(time, effect name)] for one scene. `before` is the scene that came before it."""
    v, old = scene.visual, before and before.visual
    cues: list[tuple[float, str]] = []
    L = v.layout
    same_room = old and L == old.layout == "skit3d" and v.setting3d == old.setting3d
    if old and not same_room:  # another camera in the same room is a silent cut, or a fast skit is all whooshes
        cues.append((max(0.0, start - 0.12), "whoosh"))
    if L == "title":
        cues.append((start + 0.35, "pop"))
    elif L == "big_number":
        cues += [(start + 0.35 + k * 0.1, "tick") for k in range(13)] + [(start + 1.7, "ding")]
    elif L == "chat":
        n = max(1, len(v.messages))
        step = max(0.5, (seconds - 0.6) / (n + 0.5))
        cues += [(start + 0.3 + k * step, "pop") for k in range(min(4, n))]
    elif L == "list":
        n = max(1, len(v.items))
        step = max(0.35, (seconds - 0.8) / (n + 0.5))
        cues += [(start + 0.4 + k * step, "pop") for k in range(min(4, n))]
    elif L in ("app", "comment"):
        cues.append((start + (0.4 if L == "app" else 0.6), "keyboard"))
    elif L == "step":
        cues.append((start + 0.2, "bonk"))
    elif L == "compare":
        cues += [(start + 0.3, "pop"), (start + 0.6, "thud")]
    elif L in ("skit3d", "story"):
        moods = list(v.moods) if L == "skit3d" and v.moods else [v.human]
        if same_room:  # only when somebody's mood changes
            were = dict(zip(old.cast, old.moods))
            moods = [m for who, m in zip(v.cast, moods) if were.get(who) != m]
        for m in moods[:2]:
            if MOOD_SFX.get(m):
                cues.append((start + 0.15, MOOD_SFX[m]))
                break
    if _money(v) - (_money(old) if same_room else set()):
        cues.append((start + 0.5, "cash"))
    for k, name in enumerate(getattr(scene, "sfx", []) or []):
        cues.append((start + 0.1 + 0.25 * k, name))
    return cues


def track(cues: list[tuple[float, str]], total: float, out: Path) -> Path:
    import soundfile as sf

    buf = np.zeros(int((total + 2) * SR), dtype=np.float32)
    last: dict[str, float] = {}
    for k, (t, name) in enumerate(sorted(cues)):
        if name in last and t - last[name] < 0.06:
            continue
        last[name] = t
        x = effect(name, seed=k)
        x = x * (LEVEL.get(name, 0.6) / (np.max(np.abs(x)) or 1))  # even out loudness between effects
        s = int(max(0.0, t) * SR)
        e = min(len(buf), s + len(x))
        buf[s:e] += x[: e - s]
    peak = np.max(np.abs(buf)) or 1
    if peak > 0.95:
        buf *= 0.95 / peak
    sf.write(out, buf[: int(total * SR)], SR)
    return out


# ---------- background music ----------

KEYS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9}
STYLES = {
    #        bpm, minor, progression (scale degrees, 0-based), swing, pluck, drums
    "funny": (112, False, [0, 5, 3, 4], 0.0, "pluck", "bouncy"),
    "hype": (126, True, [0, 5, 2, 6], 0.0, "saw", "four"),
    "chill": (84, False, [0, 3, 5, 4], 0.12, "pad", "lofi"),
    "dramatic": (90, True, [0, 5, 3, 4], 0.0, "pad", "toms"),
    "inspiring": (100, False, [0, 4, 5, 3], 0.0, "arp", "soft"),
}


def _midi(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def music(mood: str, seconds: float, out: Path, seed: int = 0) -> Path:
    """A simple original loop: drums, bass, chords and a few melody notes."""
    import soundfile as sf

    rng = random.Random(seed)
    bpm, minor, prog, swing, inst, drums = STYLES.get(mood, STYLES["funny"])
    root = 48 + KEYS[rng.choice(list(KEYS))]
    scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    beat = 60 / bpm
    bar = 4 * beat
    bars = 8
    n = int(bars * bar * SR)
    mix = np.zeros(n + SR, dtype=np.float32)
    nprng = np.random.default_rng(seed)

    def add(x, at):
        s = int(at * SR)
        e = min(len(mix), s + len(x))
        if e > s:
            mix[s:e] += x[: e - s]

    def kick():
        d = .25
        return _tone(np.linspace(110, 40, int(d * SR)), d) * _env(int(d * SR), .001, .08) * .9

    def snare():
        d = .2
        return (_lowpass(_noise(d, nprng), 2) * .45 + _tone(190, d) * .25) * _env(int(d * SR), .001, .05)

    def hat():
        d = .05
        h = _noise(d, nprng)
        return (h - _lowpass(h, 3)) * _env(int(d * SR), .0005, .012) * .35

    for b in range(bars):
        deg = prog[b % len(prog)]
        chord = [root + 12 + scale[(deg + k) % 7] + 12 * ((deg + k) // 7) for k in (0, 2, 4)]
        bass = root - 12 + scale[deg % 7]
        t0 = b * bar
        for q in range(8):  # eighth notes
            at = t0 + q * beat / 2 + (swing * beat / 2 if q % 2 else 0)
            if drums == "four" and q % 2 == 0:
                add(kick(), at)
            elif drums in ("bouncy", "soft", "lofi") and q in (0, 3, 5) and not (drums == "soft" and q == 5):
                add(kick() * (.6 if drums == "lofi" else 1), at)
            elif drums == "toms" and q in (0, 6):
                add(kick() * 1.1, at)
            if q in (2, 6) and drums != "soft":
                add(snare() * (.5 if drums == "lofi" else 1), at)
            if drums != "toms":
                add(hat() * (1 if q % 2 else .6), at)
            if q % 2 == 0 or inst != "pad":
                d = beat / 2 * (.9 if inst != "pad" else 1.9)
                add(_lowpass(_tone(_midi(bass), d, "tri"), 4) * _env(int(d * SR), .005, d * .6) * .35, at)
        if inst == "pad":
            for c in chord:
                d = bar
                add(_lowpass(_tone(_midi(c), d, "saw"), 18) * _env(int(d * SR), .4, 1.6) * .06, t0)
        elif inst == "arp":
            for q in range(8):
                c = chord[q % 3] + (12 if q >= 4 else 0)
                d = beat / 2
                add(_tone(_midi(c), d, "tri") * _env(int(d * SR), .003, .18) * .13, t0 + q * beat / 2)
        else:
            for q in (0, 3, 6) if inst == "pluck" else (0, 2, 4, 6):
                d = beat / 2
                for c in chord:
                    add(_lowpass(_tone(_midi(c), d, "saw" if inst == "saw" else "square"), 6)
                        * _env(int(d * SR), .002, .09 if inst == "pluck" else .15) * .05, t0 + q * beat / 2)
        if b % 2 == 1:  # a short melody answer every other bar
            for q in range(rng.choice([2, 3, 4])):
                note = root + 24 + scale[rng.choice([0, 2, 4, 5])]
                d = beat / 2
                add(_tone(_midi(note), d, "tri") * _env(int(d * SR), .003, .15) * .11, t0 + beat * 2 + q * beat / 2)
    loop = mix[:n]
    reps = int(np.ceil((seconds + 1) / (n / SR)))
    full = np.tile(loop, reps)[: int((seconds + 1) * SR)]
    fade = int(0.8 * SR)
    full[-fade:] *= np.linspace(1, 0, fade)
    full /= (np.max(np.abs(full)) or 1) / 0.8
    sf.write(out, full, SR)
    return out
