"""Loads config.yaml and secrets (environment variables)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MEDIA_DIR = ROOT / "media"


@dataclass
class Config:
    raw: dict

    def __getitem__(self, key):
        return self.raw[key]

    def get(self, key, default=None):
        return self.raw.get(key, default)

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.raw.get("timezone", "America/New_York"))

    def now(self) -> datetime:
        return datetime.now(self.tz)

    @property
    def model(self) -> str:
        return self.raw.get("model", "claude-opus-5-5")


def load_config(path: Path | None = None) -> Config:
    path = path or ROOT / "config.yaml"
    with open(path) as f:
        return Config(yaml.safe_load(f))


def secret(name: str) -> str | None:
    """Return a secret from the environment, or None if it's not set."""
    value = os.environ.get(name, "").strip()
    return value or None


def has_secrets(*names: str) -> bool:
    return all(secret(n) for n in names)


# Secrets each feature needs. A feature is skipped (with a log line) until its secrets exist.
REQUIRED = {
    "subscription": ["CLAUDE_CODE_OAUTH_TOKEN"],  # your Claude plan: writes the daily video
    "claude": ["ANTHROPIC_API_KEY"],  # paid API credits: only for `create`, the all-API version. No workflow passes this key on.
    "video": [],  # animated locally with free tools: nothing to sign up for
    "research": ["APIFY_TOKEN"],  # optional, paid: Instagram reels. YouTube research uses the YouTube secrets.
    "gemini": ["GEMINI_API_KEY"],  # free: voices that act, and watching the top Shorts so Claude can learn from them
    "telegram": ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"],
    "youtube": ["YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"],
    "buffer": ["BUFFER_API_KEY"],  # free: posts to Instagram and TikTok
    # Only for those who have their own developer app at Instagram or TikTok; Buffer does the same with one key.
    "instagram": ["IG_USER_ID", "IG_ACCESS_TOKEN"],
    "tiktok": ["TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET", "TIKTOK_REFRESH_TOKEN"],
}


def feature_ready(feature: str) -> bool:
    return has_secrets(*REQUIRED[feature])


def missing(feature: str) -> list[str]:
    return [n for n in REQUIRED[feature] if not secret(n)]
