"""The agent's memory, kept as files in data/ and committed back to the repo after each run.

- hook_bank.json   hooks that worked (from outliers and from your own hits) + hooks to test
- content_map.json topics: what worked for others, what you've made, how it did
- posts.json       every reel the agent made: status, approval, platform ids, stats
- lessons.md       one lesson per flop, read by the strategy agent
- telegram.json    Telegram update offset (so approvals aren't read twice)
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import DATA_DIR


def _path(name: str) -> Path:
    return DATA_DIR / name


def load_json(name: str, default):
    p = _path(name)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def save_json(name: str, data) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _path(name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")
    tmp.replace(_path(name))


def hook_bank() -> list[dict]:
    return load_json("hook_bank.json", [])


def save_hook_bank(hooks: list[dict]) -> None:
    save_json("hook_bank.json", hooks)


def content_map() -> dict:
    return load_json("content_map.json", {"topics": []})


def save_content_map(cm: dict) -> None:
    save_json("content_map.json", cm)


def posts() -> list[dict]:
    return load_json("posts.json", [])


def save_posts(p: list[dict]) -> None:
    save_json("posts.json", p)


def find_post(all_posts: list[dict], post_id: str) -> dict | None:
    return next((p for p in all_posts if p["id"] == post_id), None)


def lessons() -> str:
    p = _path("lessons.md")
    return p.read_text() if p.exists() else ""


def add_lesson(text: str) -> None:
    p = _path("lessons.md")
    existing = p.read_text() if p.exists() else "# Lessons\n\nOne lesson per flop. The strategy agent reads these.\n"
    p.write_text(existing.rstrip() + "\n\n" + text.strip() + "\n")
