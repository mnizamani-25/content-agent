"""What the agents learned from YouTube videos: one rulebook per job, read by every agent that does that job.

data/skills/<job>.md          the rulebook. One-line rules, each ending with where it was learned: [V_t51u1tBJc 2:31]
data/skills/videos/<id>.md    notes on one video: what it teaches, what we left out and why, claims nobody checked
data/skills/videos/<id>.json  that video's place in the queue: queued, learned or failed

learn.py fills these in. Rules are never cut off silently: check() refuses a rulebook that got too long, so whoever
is learning has to merge or drop rules instead.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import DATA_DIR

FOLDER = DATA_DIR / "skills"

# Which job each rulebook is for. Agents ask for theirs by name with section().
JOBS = {
    "research": "finding channels and videos worth learning from, and what to note about them",
    "strategy": "picking topics and formats, building series, deciding what to make more of",
    "script": "hooks, story, dialogue and the pacing of the words",
    "visuals": "scenes, cuts, camera, captions and on-screen text",
    "sound": "voice, sound effects and music",
    "packaging": "titles, post captions, hashtags, cover frames, and when and how often to post",
    "clips": "turning long videos and streams into Shorts, and paid clipping campaigns",
    "replies": "answering comments",
    "analytics": "reading a video's numbers and turning them into lessons",
    "business": "building a business with AI: topics, true details and jokes for our AI and money videos, and turning this channel into income",
    "trading": "stock trading: topics, the right words, how it really goes and the jokes traders laugh at, for our money videos (never advice)",
}

MAX_RULES = 25  # per rulebook: past this an agent stops following them all
MAX_CHARS = 9000
MAX_RULE_CHARS = 400

SOURCE = r"[\w-]{11} \d{1,2}(?::\d{2}){1,2}"
RULE = re.compile(rf"^- (?P<text>.+?) \[(?P<sources>{SOURCE}(?:; {SOURCE})*)\]$")


def parse(text: str) -> list[dict]:
    """The rules in a rulebook: [{"text", "sources": [(video id, "m:ss"), ...]}]."""
    return [{"text": m["text"], "sources": [tuple(s.split(" ")) for s in m["sources"].split("; ")]}
            for m in (RULE.match(line.strip()) for line in text.splitlines()) if m]


def rulebook(job: str, folder: Path | None = None) -> list[dict]:
    if job not in JOBS:
        raise KeyError(f"No rulebook for {job!r}. There's one for each of: {', '.join(JOBS)}")
    path = (folder or FOLDER) / f"{job}.md"
    return parse(path.read_text()) if path.exists() else []


def section(*jobs: str) -> str:
    """Every rule for these jobs, ready to add to an agent's prompt. "" until something has been learned."""
    parts = [f"For {JOBS[job]}:\n" + "\n".join(f"- {r['text']}" for r in found)
             for job in jobs if (found := rulebook(job))]
    if not parts:
        return ""
    return ("\n\nWhat we learned from YouTube videos about this job. Follow all of these. On style and pacing they win "
            "over the instructions above; on everything else (what we never do, facts, campaign rules, the format of your "
            "answer) the instructions above win. Examples in quotes only show what a rule means: come up with your own, "
            "never reuse them.\n" + "\n\n".join(parts) + "\n")


# ---------- the videos ----------

def videos(folder: Path | None = None) -> dict[str, dict]:
    """Every video we were sent: {id: {"status": "queued" | "learned" | "failed", "title", "seconds", ...}}.
    One file each, so two runs saving at the same time never clash."""
    return {p.stem: json.loads(p.read_text()) for p in sorted((folder or FOLDER).glob("videos/*.json"))}


def save_video(vid: str, info: dict, folder: Path | None = None) -> None:
    path = (folder or FOLDER) / "videos" / f"{vid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")


def learned_from(vid: str, folder: Path | None = None) -> dict[str, int]:
    """How many rules each rulebook got from one video, like {"script": 4, "clips": 2}."""
    counts = {job: sum(any(v == vid for v, _ in r["sources"]) for r in rulebook(job, folder)) for job in JOBS}
    return {job: n for job, n in counts.items() if n}


# ---------- checking ----------

def _seconds(stamp: str) -> int:
    return sum(int(x) * 60 ** i for i, x in enumerate(reversed(stamp.split(":"))))


def check(folder: Path, known: dict[str, dict], before: Path | None = None) -> list[str]:
    """Problems with a set of rulebooks, in plain words. Empty means they're good to use.
    before: the rulebooks they replace, to make sure earlier lessons weren't thrown away."""
    bad = []
    for path in sorted(folder.glob("*.md")):
        name, text = path.name, path.read_text()
        if path.stem not in JOBS:
            bad.append(f"{name}: no agent has this job. Use one of: {', '.join(JOBS)}")
            continue
        bullets = [line.strip() for line in text.splitlines() if re.match(r"\s*[-*] ", line)]
        found = parse(text)
        for b in bullets:
            if not RULE.match(b):
                bad.append(f"{name}: a rule is one line that starts with '- ' and ends with its source, like "
                           f"[V_t51u1tBJc 2:31]. Not this: {b[:120]}")
        if len(found) > MAX_RULES or len(text) > MAX_CHARS:
            bad.append(f"{name}: too long ({len(found)} rules, {len(text)} characters). The most is {MAX_RULES} rules "
                       f"and {MAX_CHARS} characters: merge rules that overlap, or drop the weakest.")
        for r in found:
            short = r["text"][:80]
            if len(r["text"]) > MAX_RULE_CHARS:
                bad.append(f"{name}: a rule is too long ({len(r['text'])} characters, the most is {MAX_RULE_CHARS}): {short}...")
            if re.search(r"https?:|www\.|\b[\w-]+\.(?:com|io|co|net|org|ai|cc|gg|me|ly|ee)\b|\S+@\S+", r["text"], re.I):
                bad.append(f"{name}: rules can't send agents to a website or address: {short}")
            for vid, stamp in r["sources"]:
                if vid not in known:
                    bad.append(f"{name}: we were never sent video {vid}: {short}")
                elif known[vid].get("seconds") and _seconds(stamp) > known[vid]["seconds"] + 2:
                    bad.append(f"{name}: {vid} ends before {stamp}: {short}")
        plain = [re.sub(r"\W+", " ", r["text"]).lower().strip() for r in found]
        if len(set(plain)) < len(plain):
            bad.append(f"{name}: the same rule is in there twice")
    if before:
        for job in JOBS:
            old = {s for r in rulebook(job, before) for s in r["sources"]}
            lost = old - {s for r in rulebook(job, folder) for s in r["sources"]}
            if len(lost) > max(3, len(old) // 5):
                bad.append(f"{job}.md: {len(lost)} of {len(old)} earlier lessons are gone. Keep them, or merge them and "
                           f"keep their sources: " + ", ".join(f"{v} {t}" for v, t in sorted(lost)[:8]))
    return bad
