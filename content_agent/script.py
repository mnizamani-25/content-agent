"""Script agent + fact-check agent.

The script agent writes the video as scenes. The fact checker searches the web for every
factual claim; anything it can't source goes back to the script agent to rewrite.
"""
from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel

from . import llm
from .config import Config
from .scenes import LAYOUT_GUIDE, SceneVisual
from .strategy import Plan

log = logging.getLogger(__name__)


class Scene(BaseModel):
    narration: str  # what the voiceover says (max ~20 words)
    visual: SceneVisual  # what's on screen while it's said


class Script(BaseModel):
    title: str
    scenes: list[Scene]
    sources_needed: list[str]  # factual claims made in the narration
    voice: str = ""  # a voice preset name from config.yaml `voices` ("" = default_voice)
    music_mood: Literal["hype", "chill", "funny", "dramatic", "inspiring"]


class ClaimCheck(BaseModel):
    claim: str
    supported: bool
    source: str  # URL, or "" if none found
    note: str


class FactCheck(BaseModel):
    claims: list[ClaimCheck]
    passes: bool


SCRIPT_SYSTEM = """You write scripts for faceless vertical videos (Reels/TikTok/Shorts).
- Open with the given hook line (you may tighten it). The first scene must hook in under 2 seconds.
- {n_scenes} scenes, each with narration of at most 20 words.
- Write for the ear, like a funny friend talking fast: contractions, short punchy sentences mixed with a
  longer one, questions, reactions ("Wait.", "Nope.", "Here's the crazy part."), and an exclamation mark
  where you'd raise your voice. No jargon. Never sound like a textbook or a news anchor.
- Total spoken length around {seconds} seconds.
- End with a payoff, then a one-line call to action (follow for more, or comment {keyword} for the guide).
- The video is animated motion graphics (no footage, no AI clips). For each scene, design the on-screen
  visual with the layouts below. The headline should punch up the narration, not repeat it word for word.
- Never use real brands' logos or imitate a real app's look; say "an AI chatbot", "a budgeting app", etc. on screen.

{layouts}
- Never show invented numbers or results as if they were real. If a scene shows an example,
  label it on screen (e.g. subtext "example") or use obviously silly placeholder values.
- List every factual claim (numbers, events, product features, quotes) in sources_needed.
- If it's a funny video: a short skit with a clear twist; the humor comes from the situation, not from mocking anyone.
"""


def write(plan: Plan, cfg: Config, feedback: str = "") -> Script:
    seconds = cfg.get("target_seconds", 35)
    system = SCRIPT_SYSTEM.format(
        n_scenes=max(5, round(seconds / 5)), seconds=seconds, keyword=cfg["replies"]["keyword"],
        layouts=LAYOUT_GUIDE,
    )
    prompt = (
        f"Topic: {plan.topic}\nNiche: {plan.niche}\nAngle: {plan.angle}\nFunny: {plan.funny}\n"
        f"Hook pattern: {plan.hook_pattern}\nHook line: {plan.hook_line}\n"
    )
    if feedback:
        prompt += f"\nThe fact checker rejected the last draft. Fix or remove these claims:\n{feedback}\n"
    return llm.ask(Script, system, prompt, model=cfg.model, effort="high")


FACT_SYSTEM = """You are a strict fact checker for short videos. For each claim, search the web and
find a reliable source (official docs, reputable news, primary data). A claim passes only with a source
that actually says it. Jokes and obvious hypotheticals in a skit don't need sources, but anything a viewer
could take as a real fact does. Report each claim, the URL, and whether it's supported."""


def fact_check(script: Script, cfg: Config) -> FactCheck:
    narration = "\n".join(s.narration for s in script.scenes)
    claims = "\n".join(f"- {c}" for c in script.sources_needed) or "(none listed; find any in the narration)"
    findings = llm.research(
        FACT_SYSTEM,
        f"Narration:\n{narration}\n\nClaims to check:\n{claims}",
        model=cfg.model,
    )
    return llm.ask(
        FactCheck,
        "Turn the fact checker's findings into structured results. passes = every claim is supported.",
        findings,
        model=cfg.model,
        effort="low",
        max_tokens=8000,
    )


def write_checked(plan: Plan, cfg: Config, max_rounds: int = 3) -> tuple[Script, FactCheck]:
    feedback = ""
    for round_no in range(1, max_rounds + 1):
        script = write(plan, cfg, feedback)
        check = fact_check(script, cfg)
        if check.passes:
            log.info("Script passed fact check on round %d", round_no)
            return script, check
        bad = [c for c in check.claims if not c.supported]
        feedback = "\n".join(f"- {c.claim} ({c.note})" for c in bad)
        log.info("Fact check sent back %d claims (round %d)", len(bad), round_no)
    raise RuntimeError(f"Script still had unsourced claims after {max_rounds} rounds:\n{feedback}")
