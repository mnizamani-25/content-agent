"""Football moments worth rebuilding in toy 3D, for the owner to pick from.

Claude researches them on the owner's plan (.github/workflows/moments.yml) and writes media/moments.json. Here they're
checked, added to data/moments.json and sent to Telegram. We rebuild what happened with our own figures: no match
footage, club badges or lookalikes.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, field_validator

from . import approval
from .config import DATA_DIR, MEDIA_DIR

LIST = DATA_DIR / "moments.json"


class Moment(BaseModel):
    title: str = Field(min_length=5, max_length=80)
    match: str = Field(min_length=5)  # who played, the competition and the date
    hook: str  # the first line of the video
    beats: list[str] = Field(min_length=3)  # what happened, in order: only what a source says
    sources: list[str] = Field(min_length=2)
    status: str = "idea"  # idea, picked or made

    @field_validator("hook")
    @classmethod
    def _short(cls, v: str) -> str:
        if not 1 <= len(v.split()) <= 8:
            raise ValueError("the hook is at most 8 words")
        return v

    @field_validator("sources")
    @classmethod
    def _links(cls, v: list[str]) -> list[str]:
        if len({u.split("/")[2] for u in v if u.startswith("http") and u.count("/") >= 2}) < 2:
            raise ValueError("needs sources from two different sites")
        return v


def _key(title: str) -> str:
    return re.sub(r"\W+", "", title.lower())


def saved() -> list[dict]:
    return json.loads(LIST.read_text()) if LIST.exists() else []


def add(found: list[dict]) -> list[Moment]:
    """Adds the new ones to the list and returns them."""
    have = saved()
    seen = {_key(m["title"]) for m in have}
    new = []
    for m in (Moment.model_validate({**x, "status": "idea"}) for x in found):
        if _key(m.title) not in seen:
            seen.add(_key(m.title))
            new.append(m)
    LIST.write_text(json.dumps(have + [m.model_dump() for m in new], indent=1, ensure_ascii=False) + "\n")
    return new


def message(new: list[Moment]) -> str:
    lines = [f"{i}. {m.title}\n   {m.match}\n   Opens: “{m.hook}”" for i, m in enumerate(new, 1)]
    return "⚽ New moments we could rebuild:\n\n" + "\n\n".join(lines) + "\n\nTell Claude in chat which one to make."


def save() -> int:
    new = add(json.loads((MEDIA_DIR / "moments.json").read_text()))
    if new:
        approval.notify(message(new))
    print(f"{len(new)} new moment(s)")
    return 0
