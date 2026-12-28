"""Asking Claude a question, on the owner's Claude plan (CLAUDE_CODE_OAUTH_TOKEN), which can't send a bill."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from typing import TypeVar

from pydantic import BaseModel

from .config import secret

T = TypeVar("T", bound=BaseModel)

def ready() -> bool:
    return bool(secret("CLAUDE_CODE_OAUTH_TOKEN"))


def _ask_on_plan(schema: type[T], system: str, prompt: str, model: str, effort: str) -> T:
    """One question to Claude Code on the owner's plan. The prompt can hold strangers' words (comments), so Claude gets no
    tools, starts in an empty folder, and the program sees none of our other secrets."""
    exe = shutil.which("claude")
    if not exe:
        subprocess.run(["npm", "install", "-g", "--silent", "@anthropic-ai/claude-code@2"], check=True, capture_output=True, timeout=300)
        exe = shutil.which("claude")
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "CLAUDE_CODE_OAUTH_TOKEN") or k.lower() in ("https_proxy", "http_proxy", "no_proxy", "node_extra_ca_certs")}
    with tempfile.TemporaryDirectory() as empty:
        r = subprocess.run([exe, "-p", "--output-format", "json", "--json-schema", json.dumps(schema.model_json_schema()), "--system-prompt", system, "--model", model,
                            "--effort", effort, "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"],
                           input=prompt, capture_output=True, text=True, env=env, cwd=empty, timeout=600)
    try:
        got = json.loads(r.stdout)
    except ValueError:
        raise RuntimeError(f"Claude didn't answer: {(r.stderr or r.stdout).strip()[-300:]}") from None
    if got.get("is_error") or got.get("structured_output") is None:
        raise RuntimeError(f"Claude gave no answer: {str(got.get('result') or got.get('subtype'))[:300]}")
    return schema.model_validate(got["structured_output"])


def ask(schema: type[T], system: str, prompt: str, *, model: str, effort: str = "high") -> T:
    """One Claude call that returns a validated `schema` instance."""
    if not ready():
        raise RuntimeError("CLAUDE_CODE_OAUTH_TOKEN isn't set")
    return _ask_on_plan(schema, system, prompt, model, effort)
