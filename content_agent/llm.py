"""Claude helpers shared by every agent."""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import TypeVar

import anthropic
from pydantic import BaseModel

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
