"""Script agent + fact-check agent.

The script agent writes the video as scenes. The fact checker searches the web for every
factual claim; anything it can't source goes back to the script agent to rewrite.
"""
from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, model_validator, Field

from . import llm, skills
from .config import Config
from .scenes import LAYOUT_GUIDE, SceneVisual
from .scenes3d import Part, Thing
from .studio.machines import mentioned
from .strategy import Plan

log = logging.getLogger(__name__)


class Scene(BaseModel):
    narration: str = ""  # what the voiceover says (max ~20 words, about 8 in a skit)
    visual: SceneVisual  # what's on screen while it's said
    speaker: Literal["narrator", "guy", "boss", "bot", "customer", "mom", "kid"] = "narrator"  # who says it (each character has a voice)
    how: str = ""  # acting direction for the voice, a few words: "whispering, scared", "deadpan, slow" ("" = from the mood)
    pause: float = 0.0  # extra silence after the line (seconds, 0-1.2): room for a look or a reaction before the next one
    chapter: int = 0  # with the script's `chapters`: which chapter this scene is in (1 = first)
    seconds: float = 0.0  # how long a scene without narration lasts (a silent reaction: 0.8-1.6; soundtrack videos: cut on the beat, e.g. 1.5-3)
    # extra sound effects at the start of this scene (on top of automatic ones): whoosh, pop, ding, boing,
    # record_scratch, cash, fail (sad trombone), thud, tick, keyboard, sparkle, buzzer, tada, drumroll,
    # swoosh_up, bonk, rimshot, alarm. Use 0-2 per scene, on the beat that's funny.
    sfx: list[Literal["whoosh", "pop", "ding", "boing", "record_scratch", "cash", "fail", "thud", "tick", "keyboard",
                      "sparkle", "buzzer", "tada", "drumroll", "swoosh_up", "bonk", "rimshot", "alarm"]] = Field(default_factory=list)


class Script(BaseModel):
    title: str
    scenes: list[Scene]
    sources_needed: list[str]  # factual claims made in the narration
    captions: Literal["classic", "punchy", "single"] = "classic"  # 3 words / 2 big words / 1 huge word at a time
    series: str = ""  # small label at the top, e.g. "HOW NETFLIX WAS BUILT"
    world: list[Literal["night", "christmas"]] = Field(default_factory=list)  # skit3d: true in the whole video (dark windows; a tree and lights)
    machine: list[Part] = Field(default_factory=list)  # "how it works" videos: the machine, described once. Every cutaway scene shows it.
    things: list[Thing] = Field(default_factory=list)  # skits: props we don't have yet, built from parts. Scenes use them by name.
    chapters: list[str] = Field(default_factory=list)  # 2-5 short chapter names shown as a timeline
    ask: str = ""  # a question viewers can answer in one word, 2-5 words, shown above LIKE - COMMENT - FOLLOW in the last seconds
    timer: bool = False  # show a running stopwatch, for "speedrun" how-tos ("do X in 30 seconds")
    voice: str = ""  # a voice preset name from config.yaml `voices` ("" = default_voice)
    music_mood: Literal["hype", "chill", "funny", "dramatic", "inspiring"]
    hud: bool = False  # open-world game screen over every scene (mini-map, wanted stars, mission text, end banner)
    soundtrack: str = ""  # path to a song file to use as the ONLY audio (music edits, e.g. a campaign's official song).
    # With a soundtrack there's no voiceover: each scene lasts `seconds`, and `narration` is optional on-screen text.
    soundtrack_start: float = 0.0  # where in the song to start (seconds), e.g. at the hook or the drop

    @model_validator(mode="after")
    def _every_cutaway_shows_the_machine(self):
        for sc in self.scenes:
            if sc.visual.layout == "cutaway" and not sc.visual.parts:
                if not self.machine:
                    raise ValueError("a cutaway scene needs the script's `machine` (a list of parts)")
                said = sc.narration.replace("*", " ").split()  # only what's named in this scene gets its label
                found = mentioned([x.label.strip() for x in [*self.machine, *sc.visual.flows]], said)
                sc.visual.parts = [p if found.get(p.label.strip()) else p.model_copy(update={"label": ""}) for p in self.machine]
        return self

    @model_validator(mode="after")
    def _things_exist(self):
        """Every thing that's held, shown or looked at closely is one we can build, and it's there when the camera looks."""
        from .studio import act, things

        own = {t.name for t in self.things}
        known = {*things.PROPS, *own}
        around: dict[str, set] = {}
        for k, sc in enumerate(self.scenes, 1):
            v = sc.visual
            if v.layout != "skit3d":
                continue
            held = {things.thing(x)[0] for x in v.holds if x}
            new = {things.thing(x)[0] for x in v.props if x and x != "none"}
            for bad in [*(held - known - {*things.HANDS}), *(new - known)]:
                raise ValueError(f"scene {k}: we have no prop {bad!r}. Pick from: {', '.join((*things.HANDS, *known) if bad in held else known)}. Or build it in the script's `things`.")
            if v.props:
                around[v.setting3d] = new
            for what in v.state:
                if what.startswith("fridge") and (what.partition("@")[2] or v.setting3d) != "kitchen":
                    raise ValueError(f"scene {k}: state {what!r} needs setting3d kitchen: that's where the fridge is.")
            for shot in v.shots:
                size, _, on = shot.partition(" ")
                on, _, place = on.partition("@")
                here = around.get(place or v.setting3d, set()) | (set() if place else held) | {n for n, at in act.MARKS.get(place or v.setting3d, {}).items() if len(at) == 4}
                if size == "insert" and on not in here:
                    raise ValueError(f"scene {k}: {shot!r} can't be filmed: nobody holds {on!r} and it isn't in the room (`props`). There: {', '.join(sorted(here)) or 'nothing'}")
        return self

    @model_validator(mode="after")
    def _family_cast_stays_separate(self):
        family, others = {"mom", "kid"}, {"guy", "boss", "bot", "customer"}
        used = {sc.speaker for sc in self.scenes} | {c for sc in self.scenes for c in sc.visual.cast}
        if used & family and used & others:
            raise ValueError("mom and kid are the Family series cast: don't mix them with guy/boss/bot/customer")
        return self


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
- Skits and dialogue: about {n_shots} scenes. One scene is one line of about 8 words, said by one person, or a silent look.
  Everything else: {n_scenes} scenes, each with narration of at most 20 words.
- Write for the ear, like a funny friend talking fast: contractions, short punchy sentences mixed with a
  longer one, questions, reactions ("Wait.", "Nope.", "He did WHAT?"), and an exclamation mark
  where you'd raise your voice. No jargon. Never sound like a textbook or a news anchor.
- Nobody may hear that an AI wrote it, in the lines, the title or the caption. Leave out: announcing what's coming ("Here's the
  thing", "Here's the crazy part", "Let's dive in"), "It's not X, it's Y", three things in a row only because three sounds nice,
  a last line that explains the joke or the lesson, long dashes, and words like "game-changer", "unlock", "effortless",
  "seamless". Say the odd, exact thing a real person would ("the lawyer above my dentist"), and never explain a joke.
- The story decides the length: one single gag is over in 12 to 18 seconds, a story that gets bigger three times takes 20 to 35.
  Around {seconds} is normal, more than 35 never. Cut every second that isn't funnier or bigger than the one before; never add any.
- A skit is one gag that happens three times, bigger each time, in the PICTURE: decide what we see each time (a prop, a heap, a
  sign whose number changes) before you write a word. At most two scenes in a row where people only talk.
- A skit ends on its punchline and one silent look right after it. Nobody says goodbye or "follow for more": in the last two and a half
  seconds LIKE, COMMENT and FOLLOW pop up by themselves at the top of the picture, with the script's `ask` above them: a question about
  this story that takes one word to answer, 2 to 5 words ("Team mom or team kid?"). Keep that corner free (no `card` there).
  The question for the comments also goes in the caption. Other videos end with a payoff, then a one-line call to action (follow for more, or
  comment {keyword} for the guide).
- Our own studio makes the pictures, for free: skits are filmed in 3D, everything else is animated motion graphics (no
  footage, no AI clips). Design every scene with the layouts below. Outside of skits, the headline should punch up the
  narration, not repeat it word for word.
- Never use real brands' logos or imitate a real app's look; say "an AI chatbot", "a budgeting app", etc. on screen.

{layouts}
- Never show invented numbers or results as if they were real. If a scene shows an example,
  label it on screen (e.g. subtext "example") or use obviously silly placeholder values.
- Sound: the small noises (cloth, keys, the room), the effects on cuts and a music bed are added for you. Only name the
  two or three sounds that make a beat funny: in a skit right in the line ("Sir. [crickets] That's a mug."), or as `sfx`
  (record_scratch on a twist, rimshot after a pun, drumroll before a reveal, tada on a win, bonk on a flop; the sad trombone
  `fail` is a cliché). The funniest sound right after a punchline is often none at all.
- Dialogue: a scene's `speaker` (guy, boss, bot, customer, mom, kid) says the line in their own voice; narrator is the
  main voice. Characters talk to each other, not to the viewer: they interrupt, misunderstand and answer the wrong thing.
- `captions`: skits always show one word at a time. For the rest, "single" (one huge word) suits storytime, "punchy" (two
  big words) suits fast hype, "classic" suits tips and lists.
- Storytime: you may stretch a word for comedy ("sooo", "nooo") at most twice per video.
- Company or "how it was built" stories: set `series` (e.g. "HOW NETFLIX WAS BUILT") and 3-4 `chapters`,
  and give each scene its `chapter` number.
- For a speedrun how-to, set `timer` to true and use `step` scenes for the steps.
- Outside of skits you may end with a `comment` scene asking for a one-word comment (e.g. Comment *BRUH* if this got you).
  Only promise to DM something if the brief says there's a guide to send.
- List every factual claim (numbers, events, product features, quotes) in sources_needed.
- If it's a funny video: a short skit with a clear twist; the humor comes from the situation, not from mocking anyone.
"""


def instructions(cfg: Config) -> str:
    """How to write a script for this channel, with everything we learned about it."""
    seconds = cfg.get("target_seconds", 25)
    return SCRIPT_SYSTEM.format(
        n_scenes=max(5, round(seconds / 5)), n_shots=round(seconds / 2.5), seconds=seconds, keyword=cfg["replies"]["keyword"],
        layouts=LAYOUT_GUIDE,
    ) + skills.section("script", "visuals", "sound")


def write(plan: Plan, cfg: Config, feedback: str = "") -> Script:
    system = instructions(cfg)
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
