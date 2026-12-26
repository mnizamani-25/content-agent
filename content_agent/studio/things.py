"""The things a joke is about and where they are, in plain numbers (no Blender in here): what exists, how big it is, where
it stands in a room, how a heap of them lies, and when each one lands if it falls in. props.py builds them.

    "duck"            one, on the floor (or on the desk)          "box:FRAGILE"     with words on it
    "duck*40"         a heap of forty                             "duck:#ff5aa0"    in another colour
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

HANDS = ("phone", "tablet", "gift", "card", "mug", "papers")  # made for hands only (sets.py)
ONE_HAND = ("phone", "card")
# Everything props.py can build, and how long its longest side is in the room, in metres (people are about 1.4 tall).
PROPS = {
    "box": .48, "laptop": .42, "printer": .50, "router": .36, "speaker": .28, "server": 1.35, "chip": .34, "brain": .32, "camera": .34, "drone": .48, "controller": .34, "battery": .34, "bulb": .34,
    "money": .46, "cash": .28, "coin": .26, "moneybag": .42, "piggy": .38, "receipt": .72, "letter": .34, "trophy": .44, "chart": 1.15,
    "pizza": .44, "burger": .34, "donut": .32, "cake": .42, "coffee": .30, "banana": .34, "popcorn": .40,
    "duck": .26, "dog": .58, "cat": .52, "teddy": .46, "football": .30, "balloon": 1.25, "rocket": .62,
    "vacuum": .42, "toaster": .38, "fridge": 1.45, "washer": .90, "clock": .36, "book": .38, "key": .30, "cactus": .46, "roll": .28, "hammer": .40, "extinguisher": .54, "cone": .48, "crown": .30,
    "shoe": .34, "suitcase": .68, "board": .54, "dishes": .40, "laundry": .46, "trash": .46, "broccoli": .34,
}
IN_HAND = {"board": .48, "receipt": .52, "laptop": .36, "letter": .33, "box": .38, "pizza": .36, "balloon": .92, "fridge": .60, "server": .60, "washer": .46, "chart": .56, "suitcase": .46, "dishes": .36, "laundry": .42, "trash": .40}  # the others: .30
SOUND = {"duck": "squeak", "teddy": "squeak", "coin": "ding", "clock": "ding", "brain": "pop_*", "dishes": "clatter", "dog": "jingle", "cat": "jingle"}  # besides the thud when it lands
# Other words for the same thing: it lands on these too.
ALSO = {"trash": "garbage rubbish", "washer": "washing machine", "fridge": "refrigerator", "money": "cash dollars bucks", "cash": "money dollars bucks", "moneybag": "money", "piggy": "savings", "letter": "mail email envelope",
        "laptop": "computer", "board": "sign", "chart": "graph stocks", "roll": "toilet paper", "vacuum": "robot", "box": "package parcel", "coffee": "latte", "football": "ball soccer", "controller": "game games", "receipt": "bill",
        "dog": "puppy", "cat": "kitten", "teddy": "bear", "shoe": "sneakers", "router": "wifi internet", "bulb": "light idea", "clock": "alarm", "server": "cloud", "speaker": "assistant", "dishes": "plates", "laundry": "clothes socks"}
DESK = .62  # how high the desk in the call center is
# Where single things stand: (x, y, turned), for the most people who are ever in that room at once. Big ones go behind them.
SPOTS = {0: [(0, -.05, 0), (.52, .10, -12), (-.52, .10, 12), (.25, .55, 0), (-.28, .55, 0), (0, -.52, 0)], 1: [(-.50, -.12, 14), (.47, -.14, -14), (-.02, -.50, 0), (-.72, .42, 14), (.72, .42, -14), (0, .55, 0)],
         2: [(-.02, -.26, 0)], 3: [(-.34, -.32, 8), (.26, -.30, -8), (-.04, -.66, 0), (0, .85, 0), (-.95, .52, 14), (.95, .50, -14)]}
# Two people and more than one thing: in a row at their feet, the last one to come in the middle.
ROW = {2: [(.24, -.36, -8), (-.28, -.36, 8)], 3: [(.50, -.42, -10), (-.54, -.42, 10), (-.02, -.48, 0)],
       4: [(.56, -.40, -10), (-.59, -.40, 10), (-.21, -.56, 5), (.18, -.56, -5), (-.02, .45, 0), (-.98, .28, 18), (.95, .30, -18)]}
BIG = {0: [(0, .30, 0), (.80, .45, -12), (-.80, .45, 12)], 1: [(-.70, .40, 14), (.64, .40, -14), (0, .95, 0)], 2: [(-.02, .55, 0), (-1.0, .50, 16), (.98, .55, -16)], 3: [(-.33, .74, 6), (.30, .76, -6), (0, .95, 0)]}
BIG_AT_HOME = [(.46, .48, -12), (-.34, .66, 10), (0, .80, 0)]  # there's a side table on the left
ON_DESK = [(.17, -.68, -8, DESK), (-.22, -.66, 10, DESK), (.82, -.50, -14, DESK), (-.45, -1.02, 10), (.45, -1.02, -10), (0, -1.10, 0)]  # when it's full: on the floor in front
BY_DESK = [(-.70, .42, 14), (1.05, .60, -16), (0, .80, 0)]
# In a heap: how thick one is (part of its longest side), and for flat things that stand up otherwise, that they lie down.
THICK = {"cash": .27, "money": .50, "letter": .30, "book": .34, "board": .22, "laptop": .50, "vacuum": .28, "coin": .40, "pizza": .50, "chip": .45, "controller": .42, "shoe": .5}
LIES = ("letter", "book", "board", "chip")
# What a heap in the living room comes to lie on: (x from, to, y from, to, how high)
SOFA = [(-.60, 1.30, .92, 1.60, .44), (-1.0, -.56, .10, .50, .52)]
PRESENTS = [(.55, .89, -.17, .13, .22), (.86, 1.30, -.28, .04, .30), (1.28, 1.64, -.05, .25, .18), (.40, .64, .08, .32, .16)]


def thing(words: str) -> tuple[str, str, int]:
    """"duck:#ff5aa0*40" -> ("duck", "#ff5aa0", 40)."""
    words, _, many = (words or "").partition("*")
    name, _, how = words.partition(":")
    return name.strip(), how.strip(), max(1, min(80, int(many))) if many.strip().isdigit() else 1


def at_their_feet(props: list) -> bool:
    """Is anything standing on the floor in front of the people, where the words usually are?"""
    return any(q[1] < -.1 and q[2] < .2 for p in props if len(p.spots) == 1 for q in p.spots)


def said(name: str, words: list[dict]) -> dict | None:
    """The spoken word that names a thing ("ducks" for a duck), so the camera can cut to it right then."""
    for call in (name, ALSO.get(name, "")):  # its own name first
        want = {x for q in re.split(r"[^a-z]+", call.lower()) if len(q) > 2 for x in (q, q + "s", q + "es", re.sub("y$", "ies", q))}
        for w in words:
            if re.sub(r"[^a-z]", "", w["w"].lower()) in want:
                return w
    return None


@dataclass
class Prop:
    """One kind of thing in the room: a single one, or a heap of them."""
    name: str
    how: str  # its colour or what's written on it
    size: float  # its longest side
    spots: list  # for each one: (x, y, z, which way it's turned, how far it leans, when it has landed; 0 = it was there all along)
    place: int = -1  # which of the usual spots it took

    @property
    def landed(self) -> float:
        return max(q[5] for q in self.spots)

    def at(self, q: tuple, t: float) -> tuple[tuple[float, float, float], float, float]:
        """Where one of them is at time t: ((x, y, z), turned, leaning). It falls, bounces once and lies still."""
        x, y, z, yaw, lean, lands = q
        if t < lands:
            left = lands - t
            return (x, y, z + min(2.6, 4.9 * left * left)), yaw + 160 * left, lean + 220 * left
        b = (t - lands) / .26
        return (x, y, z + (.16 * self.size * math.sin(math.pi * b) * (1 - b) if lands and b < 1 else 0)), yaw, lean


def _heap(name: str, n: int, size: float, at: tuple, floor: float, room: tuple, rests: list, seed: int, loose: bool) -> list[tuple]:
    """n things that lie on top of each other, the lowest first."""
    rng, r = np.random.default_rng(seed), .40 * size
    long = min(room[0], max(.55 * size, room[0] * (n / 40) ** (1 / 3) * (size / .26)))
    deep, thick, flat = min(room[1], long), THICK.get(name, .66), name in LIES
    out: list[tuple] = []

    def height(x, y):
        z = max([floor] + [h for a, b, c, d, h in rests if a < x < b and c < y < d])
        for px, py, pz, *_ in out:
            far = math.hypot(x - px, y - py)
            if far < 1.9 * r:
                z = max(z, pz + thick * size * math.sqrt(1 - (far / (1.9 * r)) ** 2))
        return z

    for i in range(n):
        if loose and n > 9 and i % 6 == 5:  # some rolled away, towards us
            tries = [(at[0] + rng.uniform(-.86, .86), rng.uniform(-.56, -.16)) for _ in range(12)]
        else:
            tries = []
            for _ in range(5):
                a, q = rng.uniform(0, 2 * math.pi), min(1.25, abs(rng.normal(0, .58)))
                tries.append((at[0] + long * q * math.cos(a), at[1] + deep * q * math.sin(a)))
        z, x, y = min((height(x, y), x, y) for x, y in tries)
        tilt = 26 * min(1.0, thick / .66) if z > floor + .02 else 0
        lean = rng.uniform(-78, -42) if flat else rng.uniform(-tilt, tilt)
        out.append((round(x, 4), round(y, 4), round(z, 4), round(float(rng.uniform(-75, 75)), 1), round(float(lean), 1)))
    return sorted(out, key=lambda q: q[2])


def arrange(settings: list[str], people: list[int], starts: list[float], wanted: list[list[str]], sizes: dict | None = None, christmas: bool = False, words: list | None = None) -> list[tuple[list[Prop], str]]:
    """For every scene: what's in the room, and the name of what's new. Things stay until a later scene in the same room lists
    others (["none"] = clear). What appears in a room we were already looking at falls in from above, on the word that names it."""
    most, row = {}, {}
    for s, n, want in zip(settings, people, wanted):
        most[s] = max(most.get(s, 0), n)
        row[s] = max(row.get(s, 0), sum(many == 1 and PROPS.get(name, .4) <= .75 for name, _, many in map(thing, want)))
    there: dict[str, list[Prop]] = {}
    out = []
    for i, (room, want) in enumerate(zip(settings, wanted)):
        fresh = ""
        if want:
            old = {(p.name, p.how, len(p.spots)): p for p in there.get(room, [])}
            asked = [thing(w) for w in want if w.strip() and w.strip() != "none"]
            keep = [old[q] for q in asked if q in old]
            falls, late = bool(i) and settings[i - 1] == room, 0
            for name, how, many in asked:
                if (name, how, many) in old:
                    continue
                lands = None
                if falls:
                    w = said(name, words[i]) if words else None
                    lands = starts[i] + (w["s"] + .14 if w and w["s"] > .3 else .56 + .42 * late)
                    late += 1
                keep.append(_put(name, how, many, (sizes or {}).get(name) or PROPS.get(name, .4), room, most[room], row[room], [p.place for p in keep], lands, christmas, seed=sum(map(ord, name)) + 7 * i))
                fresh = fresh or name
            there[room] = keep
        out.append((there.get(room, []), fresh))
    return out


def _put(name, how, many, size, room, people, row, taken, lands, christmas, seed) -> Prop:
    desk = room == "callcenter"
    if many > 1:
        rests = [] if room != "home" else SOFA + (PRESENTS if christmas else [])
        at, floor, space, size = ((.10, -.52), DESK, (.62, .20), min(size, .25)) if desk else ((.06, .58), 0.0, (.56, .34), size)
        spots = _heap(name, many, size, at, floor, space, rests, seed, loose=not desk)
        spread = min(1.15, .20 + .024 * many)
        return Prop(name, how, size, [(*q, round(lands + spread * k / many, 3) if lands else 0.0) for k, q in enumerate(spots)])
    big = size > .75
    free = (BY_DESK if big else ON_DESK) if desk else BIG_AT_HOME if big and room == "home" and people < 2 else BIG[min(3, people)] if big else ROW[min(4, row)] if people == 2 and row > 1 else SPOTS[min(3, people)]
    k = next((k for k in range(len(free)) if k + 10 * big not in taken), len(free) - 1)
    x, y, yaw, *z = free[k]
    return Prop(name, how, min(size, .32) if z else size, [(x, y, z[0] if z else 0.0, yaw, 0.0, round(lands, 3) if lands else 0.0)], k + 10 * big)
