"""How each mood looks on a face."""
from __future__ import annotations

# Each mood: eyes (open, width, slant, lower lid, happy arc, wide = big white cartoon eyes), brows (height, angle, curve),
# mouth (width, open, smile, round). The mouth's `open` is what it does when nobody's talking.
MOODS = {
    "neutral": dict(open=1, brow=0, angle=0, curve=.3, mw=.8, mo=0, smile=.25),
    "happy": dict(open=1, low=.18, brow=.25, angle=-.05, curve=.5, mw=1.05, mo=.25, smile=.9),
    "shocked": dict(open=1.05, wide=1, brow=1.15, angle=-.1, curve=.6, mw=.6, mo=.75, smile=-.05, round=.9),
    "angry": dict(open=.72, slant=.55, low=.12, brow=-.55, angle=.5, curve=-.05, mw=.85, mo=.12, smile=-.75),
    "panicking": dict(open=1.05, wide=.85, brow=.95, angle=-.42, curve=.2, mw=1.0, mo=.55, smile=-.55),
    "crying": dict(open=.62, slant=-.35, low=.2, brow=.35, angle=-.5, curve=.1, mw=.95, mo=.4, smile=-.95),
    "sleeping": dict(open=.04, brow=.05, angle=-.1, curve=.4, mw=.4, mo=.2, smile=0, round=.8),
    "thinking": dict(open=.85, brow=.3, angle=.05, curve=.3, mw=.55, mo=0, smile=-.2, side=.35, lift=.8, gx=.6, gz=.7),
    "smug": dict(open=.5, slant=.08, low=.1, brow=.15, angle=.1, curve=.35, mw=.9, mo=0, smile=.7, side=.6, lift=.9),
    "laughing": dict(open=1, arc=1, brow=.55, angle=-.1, curve=.6, mw=1.15, mo=.85, smile=.85),
    "sweating": dict(open=.95, brow=.55, angle=-.38, curve=.15, mw=.9, mo=.1, smile=-.35, wavy=1),
    "deadpan": dict(open=.52, brow=-.22, angle=.02, curve=0, mw=.75, mo=0, smile=-.05),
    "confused": dict(open=.95, brow=.35, angle=-.12, curve=.3, mw=.6, mo=.05, smile=-.3, side=.3, lift=1.1),
    "sad": dict(open=.75, slant=-.3, brow=.25, angle=-.45, curve=.1, mw=.7, mo=0, smile=-.7),
}
FACE = ("open", "arc", "wide", "slant", "low", "brow", "angle", "curve", "lift", "mw", "mo", "smile", "round", "side", "wavy", "gx", "gz")


def face_of(mood: str) -> dict:
    return {k: float(MOODS.get(mood, MOODS["neutral"]).get(k, 0)) for k in FACE}
