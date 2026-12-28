"""Strategy agent: picks today's topic, hook and style."""
from __future__ import annotations

import json

from pydantic import BaseModel

from . import llm, skills, state
from .config import Config


class Plan(BaseModel):
    topic: str
    niche: str
    angle: str  # the specific take that makes it worth watching
    funny: bool
    hook_pattern: str  # which proven hook pattern to use
    hook_line: str  # the opening line, written for this topic
    style: str  # one of the configured theme names (the video's color look)
    why: str  # one or two sentences: the evidence behind this pick


SYSTEM = """You are the strategy agent for a faceless short-form video channel.
Pick ONE topic for today's 15-35 second vertical video.

Rules:
- Prefer topics that clearly won for other creators (see the content map evidence) and that this channel hasn't made yet.
- Use a hook pattern from the hook bank. Favor "proven" hooks; occasionally try a "testing" one.
- Respect the lessons: they come from this channel's own flops.
- Balance niches by their weights, and don't repeat the same niche 3 days in a row.
- If today is a funny day, make it a comedic skit that still teaches or reveals something real.
- Rotate themes; don't use the same theme two days in a row.
- Mass appeal first: a 16-year-old and their parent should both get the idea in 3 seconds.
  Pick everyday, relatable topics (school, work, phones, saving or making money, AI doing funny or
  surprising things, "things nobody tells you"). Avoid developer topics and jargon (APIs, tokens,
  endpoints, MCP, models, benchmarks) unless you can explain it like a funny story.
- Prefer research items with big views AND a big ratio; skip ones that only did well on a tiny niche channel.
- Make most videos 3D comedy skits (the skit3d layout): the guy, his boss, the robot and the customer acting
  out a relatable moment at the call center, at home, in the kitchen, in an office, on a street, in a store or on a stage, filmed like a
  sitcom. Pick a situation with two people who react very differently (the panicking caller and the bored expert):
  people laugh at the face of the one who listens. Something you can SEE should go wrong. Call-center skits are a running
  series ("the AI called the help desk", "the customer is the AI"). Escalate every scene; end on a twist. Use plain
  tip/list videos at most twice a week. Videos marked test_video were tests: don't repeat their topics either.
- Formats that are working right now (mix them up across days):
  a mini-story skit with the guy at his desk and the robot ("When the AI works the night shift..."),
  a "speedrun" how-to with a running stopwatch ("Do X in 30 seconds", step by step),
  quick lists of tricks, dialogue skits where the guy, his boss and the robot banter in their own voices,
  relatable storytime with escalating stakes ("First day at my job, and the AI..."),
  "How [company] was built" stories with chapters (business days), and "X explained like a caveman"
  (super simple words, a little dumb on purpose). Funny days are usually skits or storytime.
  Once or twice a week: a "How it actually works" cutaway (the cutaway layout: a real-looking 3D model of an everyday machine,
  cut open, with the energy flowing through it): car engine, jet engine, electric car motor, fridge, AC, solar panel, phone
  battery, toilet flush, espresso machine. Every scene in it uses that layout. Never weapons, weapon parts or suppressors.
- Follow data/playbook.md (in the brief): start mid-action, 15-35 seconds, escalate, end on a twist or a loop.
  Help Desk skits are role reversals (the robot scams the scammer, support "built different") or the
  impossible customer. Cutaways show the inside of everyday things, journeys or "spot the mistake".
  Comedy is one relatable struggle with one physical gag.
- Family is its own category with its own cast: only mom and the kid, at home or in the kitchen, series label "FAMILY". They never
  appear in other videos, and the guy, boss, robot and customer never appear in Family videos.
- No medical, legal or investment advice framed as instructions; no claims about real people you can't back up.
"""


def plan_today(cfg: Config, topic: str | None = None) -> Plan:
    today = cfg.now()
    weekday = today.strftime("%a").lower()
    funny = weekday in [d.lower()[:3] for d in cfg.get("funny_days", [])]
    recent = state.posts()[-14:]
    recent_summary = [
        {"date": p.get("date"), "topic": p.get("plan", {}).get("topic"), "niche": p.get("plan", {}).get("niche"),
         "style": p.get("plan", {}).get("style"), "result": p.get("result")}
        for p in recent
    ]
    hooks = state.hook_bank()[-60:]
    topics = state.content_map()["topics"][-80:]

    prompt = f"""Today is {today:%A %B %d, %Y}. Funny day: {"YES" if funny else "no"}.

Niches (name, weight, description):
{json.dumps(cfg["niches"], indent=1)}

Themes (color looks): {json.dumps([t["name"] for t in cfg["themes"]])}

Content map (topics that won elsewhere, and ours):
{json.dumps(topics, indent=1, ensure_ascii=False)}

Hook bank:
{json.dumps(hooks, indent=1, ensure_ascii=False)}

Our last 14 videos:
{json.dumps(recent_summary, indent=1, ensure_ascii=False)}

Lessons from our flops:
{state.lessons() or "(none yet)"}
"""
    if topic:
        prompt += f"\nThe owner picked today's topic: {topic}\nPlan the video around it.\n"
    plan = llm.ask(Plan, SYSTEM + skills.section("strategy", "research", "business", "trading"), prompt, model=cfg.model, effort="high")
    plan.funny = funny or plan.funny
    return plan
