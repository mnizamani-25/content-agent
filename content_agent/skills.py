"""What the agents learned from YouTube videos: one rulebook per job, read by every agent that does that job.

data/skills/<role>.md        the rulebook. Short rules, each ending with where it was learned: [V_t51u1tBJc 2:31]
data/skills/videos/<id>.md   notes on one video: what it teaches, what to ignore, claims nobody checked
data/skills/index.json       every video sent to us, and whether it's queued, learned or failed

learn.py fills these in. Nothing here is ever cut off silently: check() refuses rulebooks that got too long, so the
agent that learns has to merge or drop rules instead.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import DATA_DIR

FOLDER = DATA_DIR / "skills"

# Which job each rulebook is for. Agents ask for theirs by name (see rules()).
ROLES = {
    "strategy": "picking topics and formats, building series, deciding what to make more of",
    "script": "hooks, story, dialogue and the pacing of the words",
    "visuals": "scenes, cuts, camera, captions and on-screen text",
    "sound": "voice, sound effects and music",
    "packaging": "titles, post captions, hashtags, the cover frame, and when and how often to post",
    "clips": "turning long videos and streams into Shorts",
    "replies": "answering comments",
    "analytics": "reading a video's numbers and turning them into lessons",
}

MAX_RULES = 30  # per rulebook: past this an agent stops following them all
MAX_CHARS = 9000
MAX_RULE_CHARS = 420

SOURCE = r"[\w-]{11} \d{1,2}(?::\d{2}){1,2}"
RULE = re.compile(rf"^- (?P<text>.+?) \[(?P<sources>{SOURCE}(?:; {SOURCE})*)\]$")


def load_index(folder: Path | None = None) -> dict:
    path = (folder or FOLDER) / "index.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save_index(index: dict, folder: Path | None = None) -> None:
    path = (folder or FOLDER) / "index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")


def parse(text: str) -> list[dict]:
    """The rules in a rulebook: [{"text", "sources": [(video id, "m:ss"), ...]}]."""
    out = []
    for line in text.splitlines():
        m = RULE.match(line.strip())
        if m:
            out.append({"text": m["text"], "sources": [tuple(s.split(" ")) for s in m["sources"].split("; ")]})
    return out


def rules(*roles: str, folder: Path | None = None) -> str:
    """The rules for these jobs, ready to paste into an agent's prompt. "" if nothing has been learned yet."""
    out = []
    for role in roles:
        if role not in ROLES:
            raise KeyError(f"No rulebook for {role!r}; there's one for each of: {', '.join(ROLES)}")
        path = (folder or FOLDER) / f"{role}.md"
        found = parse(path.read_text()) if path.exists() else []
        if found:
            out.append(f"For {ROLES[role]}:\n" + "\n".join(f"- {r['text']}" for r in found))
    return "\n\n".join(out)


def section(*roles: str, folder: Path | None = None) -> str:
    """The same rules with a heading, or "" so prompts stay clean until there's something to say."""
    text = rules(*roles, folder=folder)
    return (f"\n\nWhat we learned from YouTube videos about this job. Follow these unless they clash with the rules "
            f"above:\n{text}\n") if text else ""


def check(folder: Path, index: dict) -> list[str]:
    """Problems with a set of rulebooks, in plain words. Empty means they're good to use."""
    bad = []
    for path in sorted(folder.glob("*.md")):
        role = path.stem
        if role not in ROLES:
            bad.append(f"{path.name}: there's no agent for this. Use one of: {', '.join(ROLES)}")
            continue
        text = path.read_text()
        bullets = [ln.strip() for ln in text.splitlines() if ln.lstrip().startswith("- ")]
        found = parse(text)
        if len(found) != len(bullets):
            wrong = next(b for b in bullets if not RULE.match(b))
            bad.append(f"{path.name}: every rule must be one line that ends with its source, like [V_t51u1tBJc 2:31]. This one doesn't: {wrong[:120]}")
        if len(found) > MAX_RULES or len(text) > MAX_CHARS:
            bad.append(f"{path.name}: too long ({len(found)} rules, {len(text)} characters; the most is {MAX_RULES} and {MAX_CHARS}). Merge or drop rules.")
        for r in found:
            if len(r["text"]) > MAX_RULE_CHARS:
                bad.append(f"{path.name}: rule is too long ({len(r['text'])} characters, the most is {MAX_RULE_CHARS}): {r['text'][:80]}...")
            if re.search(r"https?://|www\.|\S+@\S+\.\w", r["text"]):
                bad.append(f"{path.name}: rules can't contain links or addresses: {r['text'][:100]}")
            for vid, stamp in r["sources"]:
                if vid not in index:
                    bad.append(f"{path.name}: unknown video {vid} in: {r['text'][:80]}")
                elif index[vid].get("seconds") and _seconds(stamp) > index[vid]["seconds"] + 2:
                    bad.append(f"{path.name}: {vid} is shorter than {stamp}: {r['text'][:80]}")
        texts = [re.sub(r"\W+", " ", r["text"]).lower().strip() for r in found]
        if len(set(texts)) < len(texts):
            bad.append(f"{path.name}: the same rule is in there twice")
    return bad


def _seconds(stamp: str) -> int:
    return sum(int(x) * 60 ** i for i, x in enumerate(reversed(stamp.split(":"))))


def learned_from(vid: str, folder: Path | None = None) -> dict[str, int]:
    """How many rules each rulebook got from one video, e.g. {"script": 4, "clips": 2}."""
    out = {}
    for role in ROLES:
        path = (folder or FOLDER) / f"{role}.md"
        n = sum(any(v == vid for v, _ in r["sources"]) for r in parse(path.read_text())) if path.exists() else 0
        if n:
            out[role] = n
    return out
