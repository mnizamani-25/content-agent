"""Narration (free local voice), crowd, whistle, kicks and music for the corner test. Writes voice.json and audio.wav."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf

from content_agent import sound, tts

HERE = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "media")
HERE.mkdir(parents=True, exist_ok=True)
SR = 24000
TEXT = [  # what's said, pause after
    ("Barcelona turned their backs.", .25),
    ("Seventy-ninth minute. Three-all over two games.", .3),
    ("Liverpool win a corner. Barcelona switch off.", .3),
    ("A ball boy rolls over a spare ball.", .3),
    ("Alexander-Arnold puts it down, and walks away.", .25),
    ("Shaqiri can take it. Nothing to see here.", .35),
    ("Then he spots Origi. All alone.", .25),
    ("Their keeper is still giving orders.", .25),
    ("He spins back, and whips it in.", .3),
    ("Origi! Goal! Liverpool are going to the final.", .6),
    ("Would you have seen it coming?", .3),
]
lines, clips, t = [], [], .15
for text, gap in TEXT:
    x = tts._trim(tts.speak(text, "am_michael", 1.1))
    d = len(x) / SR
    lines.append({"text": text, "start": round(t, 3), "end": round(t + d, 3)})
    clips.append((t, x))
    t += d + gap
(HERE / "voice.json").write_text(json.dumps({"lines": lines}))
end = lines[-1]["end"] + .8
n = int(end * SR)
T = [l["start"] for l in lines]
KICK = T[8] + .75
SHOT = max(KICK + 1.05, T[9] + .05)
NET = SHOT + .3
time = np.arange(n) / SR
rng = np.random.default_rng(1)
voice = np.zeros(n)
for at, x in clips:
    i = int(at * SR)
    voice[i:i + len(x)] += x[:n - i]
voice *= .9 / max(1e-6, np.abs(voice).max())
# crowd: filtered noise that breathes, holds its breath at the kick and roars at the goal
noise = sound._filter(rng.standard_normal(n).astype(np.float32), low=180, high=2200)
noise /= np.abs(noise).max()
level = np.interp(time, [0, T[6], KICK, SHOT, NET, NET + .3, NET + 2.5, end], [.11, .13, .2, .25, .3, .95, .55, .35])
wob = 1 + .25 * np.interp(time, np.linspace(0, end, int(end * 3)), rng.uniform(-1, 1, int(end * 3)))
crowd = noise * level * wob


def mono(x):
    x = np.asarray(x)
    if x.ndim == 2:
        x = x.mean(0 if x.shape[0] < x.shape[1] else 1)
    return sound_rate(x)


def sound_rate(x):
    r = getattr(sound, "SR", getattr(sound, "RATE", SR))
    return x if r == SR else np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / r)), np.arange(len(x)), x)


def add(track, at, x, gain):
    i = int(at * SR)
    x = x[:n - i] if i < n else x[:0]
    if len(x):
        track[i:i + len(x)] += x / max(1e-6, np.abs(x).max()) * gain


fx = np.zeros(n)
for at, name, gain in ((T[3] + .5, "put_1", .4), (KICK, "thud_1", .8), (SHOT, "thud_2", .9), (NET, "boom", .5), (T[6] + .2, "pop_1", .5), (T[1], "whistle", 0)):
    if gain:
        add(fx, at, mono(sound.load(name)), gain)
u = np.arange(int(.45 * SR)) / SR
add(fx, NET + 1.9, np.sin(2 * np.pi * 2900 * u + 3 * np.sin(2 * np.pi * 38 * u)) * np.minimum(1, (.45 - u) * 12), .22)
music = mono(sound.music("dramatic", end, seed=4, end_hit=NET)).astype(np.float64)[:n]
music = np.pad(music, (0, n - len(music)))
music /= max(1e-6, np.abs(music).max())
talking = np.clip(np.convolve(np.abs(voice), np.ones(2400) / 2400, "same") * 14, 0, 1)
mixed = voice + fx * .7 + crowd * .5 * (1 - .45 * talking) + music * .2 * (1 - .5 * talking) * ("--no-music" not in sys.argv)
mixed = np.tanh(mixed * 1.05)
sf.write(HERE / "audio.wav", mixed.astype(np.float32), SR)
print("seconds", round(end, 2), [l["start"] for l in lines])
