"""Claude helpers shared by every agent.

On GitHub everything goes through the owner's Claude plan (CLAUDE_CODE_OAUTH_TOKEN), which can't send a bill. With only an
ANTHROPIC_API_KEY (paid credits), the same questions go to the API; none of our workflows pass that key on.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TypeVar

import anthropic
from pydantic import BaseModel

from .config import secret

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# If Claude declines a request, the API retries it on a fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_client: anthropic.Anthropic | None = None


class ClaudeRefused(RuntimeError):
    pass


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def ready() -> bool:
    return bool(secret("CLAUDE_CODE_OAUTH_TOKEN") or secret("ANTHROPIC_API_KEY"))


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


def image_block(path: Path) -> dict:
    data = base64.standard_b64encode(Path(path).read_bytes()).decode()
    media = "image/png" if str(path).endswith(".png") else "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def ask(
    schema: type[T],
    system: str,
    content: str | list,
    *,
    model: str,
    effort: str = "high",
    max_tokens: int = 16000,
) -> T:
    """One Claude call that returns a validated `schema` instance."""
    if secret("CLAUDE_CODE_OAUTH_TOKEN") and isinstance(content, str):
        return _ask_on_plan(schema, system, content, model, effort)
    resp = client().beta.messages.parse(
        model=model,
        max_tokens=max_tokens,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        output_config={"effort": effort},
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=schema,
    )
    if resp.stop_reason == "refusal":
        raise ClaudeRefused(getattr(resp.stop_details, "explanation", None) or "Claude declined")
    if resp.parsed_output is None:
        raise RuntimeError(f"Claude returned no structured output (stop_reason={resp.stop_reason})")
    return resp.parsed_output


def research(system: str, prompt: str, *, model: str, max_searches: int = 8) -> str:
    """A Claude call with web search. Returns Claude's final text (with sources inline)."""
    messages = [{"role": "user", "content": prompt}]
    tools = [{"type": "web_search_20260318", "name": "web_search", "max_uses": max_searches}]
    for _ in range(5):  # resume if the server pauses a long search turn
        resp = client().beta.messages.create(
            model=model,
            max_tokens=16000,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": "high"},
            system=system,
            tools=tools,
            messages=messages,
        )
        if resp.stop_reason == "refusal":
            raise ClaudeRefused(getattr(resp.stop_details, "explanation", None) or "Claude declined")
        if resp.stop_reason != "pause_turn":
            break
        messages = messages + [{"role": "assistant", "content": resp.content}]
    return "\n".join(b.text for b in resp.content if b.type == "text")
