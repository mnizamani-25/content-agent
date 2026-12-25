"""The 3D studio without Blender: acting, camera, captions, sound, voices, and putting the pieces together."""
import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from content_agent import align, gemini, sound, tts, voices
from content_agent.config import load_config
from content_agent.scenes import SceneVisual
from content_agent.script import Scene, Script
from content_agent.studio import act, director, machines, moods

SAMPLE = Path("examples/helpdesk_christmas.json")
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def words(text: str, each: float = .3) -> list[dict]:
    return [{"w": w.replace("*", ""), "s": round(.1 + i * each, 2), "e": round(.1 + (i + .85) * each, 2), **({"key": 1} if "*" in w else {})} for i, w in enumerate(text.split())]


def scene(start, end, speaker="guy", **visual) -> dict:
    v = SceneVisual(layout="skit3d", headline="", **{"cast": ["guy", "bot"], "moods": ["happy", "happy"], **visual})
    return {"start": start, "end": end, "speaker": speaker, "words": words("one two three four five"), "visual": v.model_dump()}


def shots_of(*scenes) -> list[act.Shot]:
    return act.plan_shots(act.make_takes(list(scenes)), list(scenes))


# ----- the words -----
def test_a_sound_written_in_a_line_lands_on_its_word_and_is_never_said():
    text, cues = director.cues_in("Sir. [crickets] That's a *mug*. [boom]")
    assert text == "Sir. That's a *mug*." and cues == [(1, "crickets"), (4, "boom")]
    assert tts._clean("Sir. [crickets] That's a *mug*.") == "Sir. That's a mug."


def test_numbers_are_matched_the_way_theyre_said():
    assert align.spoken("$9,999") == "nine thousand nine hundred ninety nine dollars".split()
    assert align.spoken("100%") == ["one", "hundred", "percent"] and align.spoken("—") == []


def hum(seconds: float, hz: float = 220) -> np.ndarray:
    return (.2 * np.sin(2 * np.pi * hz * np.arange(int(24000 * seconds)) / 24000)).astype(np.float32)


def test_silence_cant_be_cut_into_lines():
    assert align.split(np.zeros(24000, np.float32), 24000, ["Hello there", "Who is this"]) is None


def test_a_recording_that_cant_be_matched_is_cut_at_the_right_silences():
    texts = ["Hello?", "My brand new tablet is dead and I have no idea what to do about it", "Sir. That's a mug.", "Oh."]
    quiet, sounds, ends = np.zeros(2400, np.float32), [], []
    for text in texts:  # a short silence after every fourth word, a longer one after every line
        said = [hum(.09 * len(w) + .05) for w in text.split()]
        for k, w in enumerate(said):
            sounds += [w, quiet] if k % 4 == 3 and k < len(said) - 1 else [w]
        ends.append(sum(map(len, sounds)))
        sounds.append(np.zeros(6000, np.float32))
    cuts = [b for _, b in align._by_pauses(np.concatenate(sounds), 24000, texts)][:-1]
    assert all(end < cut < end + 6000 for cut, end in zip(cuts, ends))


# ----- captions -----
def test_the_word_that_matters_gets_its_own_caption():
    groups = [" ".join(w["w"] for w in g) for g in director.chunks(words("why is the tree *dark?*", .16))]
    assert groups[-1] == "dark?" and all(len(g) <= 14 for g in groups)
    slow = director.chunks(words("Merry Christmas everyone", .4))
    assert [len(g) for g in slow] == [1, 1, 1]


def test_captions_stay_inside_their_scene(tmp_path):
    script = Script(title="t", sources_needed=[], music_mood="funny", series="HELP DESK #9", scenes=[
        Scene(narration="Is it *plugged* in?", speaker="guy", visual=SceneVisual(layout="skit3d", headline="He called *tech support*", cast=["guy"]))])
    ass = director.captions(script, [{"index": 0, "start": 0, "end": 1.4, "solid": True, "words": words("Is it *plugged* in?"),
                                      "visual": script.scenes[0].visual.model_dump()}], tmp_path / "c.ass").read_text()
    lines = [x.split(",", 9) for x in ass.splitlines() if x.startswith("Dialogue")]
    assert all("0:00:00.00" <= x[1] < x[2] <= "0:00:01.40" for x in lines)
    assert any(x[3] == "label" and x[9].endswith("HELP DESK #9") for x in lines) and any(x[3] == "title" and "tech support" in x[9] for x in lines)
    assert any(f"{director.YELLOW}plugged" in x[9] for x in lines)


# ----- acting and camera -----
@pytest.mark.parametrize("desk", [True, False])
def test_every_pose_and_mood_moves_and_never_breaks(desk):
    feelings = list(moods.MOODS)
    takes = act.make_takes([scene(i * 2., i * 2. + 2, setting3d="callcenter" if desk else "home", moods=[feelings[i % len(feelings)], "neutral"], actions=[pose, ""])
                            for i, pose in enumerate([*act.POSES, *act.POSES])])
    for take in takes:
        for m in take.members:
            p = act.Performance(m, take)
            poses = [np.array(list(p.at(t)[0].values()), dtype=object) for t in (0, .5, 1.2, 1.9)]
            assert all(np.isfinite(float(x)) for q in poses for x in q if np.isscalar(x)), m.action


def test_the_camera_cuts_often_and_never_to_the_same_picture():
    shots = shots_of(scene(0, 2.4), scene(2.4, 5.6, "bot"), scene(5.6, 9.8), scene(9.8, 11, "bot", moods=["shocked", "happy"]))
    assert all(a.end == pytest.approx(b.start) for a, b in zip(shots, shots[1:]))
    assert all((a.kind, a.on) != (b.kind, b.on) for a, b in zip(shots, shots[1:]))
    assert max(s.end - s.start for s in shots) < 3.3


def test_what_someone_shows_is_never_under_the_caption():
    shots = shots_of(scene(0, 3, "customer", cast=["customer"], moods=["panicking"], holds=["tablet:dead"], actions=["show"], shots=["medium customer", "closeup customer"]))
    assert [(s.kind, s.on) for s in shots] == [("medium", "customer"), ("insert", "tablet")]


def test_the_lights_go_out_while_we_watch():
    shots = shots_of(scene(0, 3, "bot", setting3d="callcenter", state=["lights off@home"], shots=["closeup bot", "insert tree@home"]))
    assert [(s.kind, s.lit) for s in shots] == [("closeup", False), ("insert", True), ("insert", False)]
    assert ("lights_out") in [name for _, name in director._noises(act.make_takes([scene(0, 3)]), shots)[0]]


@pytest.mark.parametrize("place", act.MARKS)
def test_everyone_has_their_own_spot_in_every_place(place):
    for cast in (["guy"], ["guy", "boss"], ["guy", "boss", "customer"]):
        spots = [m.at[0] for m in act.make_takes([scene(0, 3, cast=cast, moods=["happy"] * len(cast), setting3d=place)])[0].members]
        assert all(b - a > .35 for a, b in zip(sorted(spots), sorted(spots)[1:])), (place, spots)
        assert spots == sorted(spots) or place == "callcenter" and spots[0] == 0, (place, spots)  # left to right; the guy keeps his desk


def test_a_silent_look_goes_to_the_trouble_and_then_to_us():
    s = {**scene(0, 2, cast=["customer"], moods=["shocked"], setting3d="home"), "words": []}
    take = act.make_takes([s])[0]
    turn = [act.Performance(take.members[0], take).at(t)[0]["turn"] for t in (1.1, 1.9)]
    assert abs(turn[0]) > abs(turn[1]) + 8, turn


def test_a_card_is_gone_before_the_camera_cuts_to_a_face(tmp_path):
    script = Script.model_validate_json(SAMPLE.read_text())
    s = {**scene(5, 9, card="5 minutes later"), "solid": True}
    for cut, end in ((None, "0:00:06.50"), (6.2, "0:00:06.20"), (5.3, "0:00:06.00")):  # long enough to read, whatever happens
        text = director.captions(script, [{**s, "cut": cut} if cut else s], tmp_path / "c.ass").read_text()
        assert f"Dialogue: 2,0:00:05.00,{end}," in text


# ----- machines -----
PUMP = [{"shape": "box", "size": [3, 4, 2], "color": "#4d7fb8", "label": "Housing"},
        {"shape": "cylinder", "size": [.8, .7], "pos": [0, 1, 0], "solid": True, "move": [0, .6, 0], "speed": 1, "label": "Piston"},
        {"shape": "gear", "size": [.9, .3, 16], "pos": [0, -1.2, .3], "solid": True, "spin": 1, "label": "Drive gear"},
        {"shape": "pipe", "size": [.3], "points": [[-3, 2.5, 0], [-2, 2.3, 0], [-1, 1.8, 0]], "color": "#3f8ef0"},
        {"shape": "coil", "size": [.4, 1, 6], "pos": [1, 1, 0], "solid": True}, {"shape": "fan", "size": [.7, .3, 7], "pos": [1, -1, 0], "solid": True, "spin": 1}]
WATER = [{"points": [[-3, 2.5, 0], [-2, 2.3, 0], [-1, 1.8, 0], [0, 1.6, 0]], "color": "#6fd0ff", "label": "Water in"}]


def machine_scene(start, end, text, **visual):
    said = text.split()
    words = [{"w": w, "s": round(.1 + (end - start - .3) * k / len(said), 2), "e": round(.1 + (end - start - .3) * (k + .8) / len(said), 2)} for k, w in enumerate(said)]
    v = SceneVisual(layout="cutaway", headline="", **{"parts": PUMP, "flows": WATER, **visual}).model_dump()
    return {"start": start, "end": end, "index": 0, "speaker": "narrator", "words": words, "visual": v}


@pytest.mark.parametrize("camera", ["push_in", "orbit", "whip", "shake", "low_angle", "closeup"])
def test_a_machine_stays_in_the_picture_and_its_labels_on_their_parts(camera):
    s = machine_scene(4, 8.5, "Water comes in here and then the piston pushes it all down to the gear", camera=camera)
    m = machines.Machine(s["visual"])
    shots = act.plan_shots(act.make_takes([s]), [s])
    assert [x.kind for x in shots] == ["machine", "machine"] and shots[0].start == 4 and shots[-1].end == 8.5 and shots[0].end == shots[1].start
    whole = shots[1 if camera == "closeup" else 0].view
    corners = [whole.seen(c, t) for t in (whole.start + .4, whole.end) for p in m.parts for c in p.corners()]
    assert all(-90 < x < 1170 and 150 < y < 1330 for x, y in corners), (min(corners), max(corners))
    tags = machines.labels(m, s, [x.view for x in shots], director.FONTS / "Fredoka-Bold.ttf")
    said = {w["w"]: 4 + w["s"] for w in s["words"]}
    first = {b["text"]: b["start"] for b in reversed(tags)}
    assert abs(first["Piston"] - said["piston"]) < .11 and abs(first["Water in"] - said["Water"]) < .11, first
    for b in tags:
        assert b["w"] / 2 < b["x"] < 1080 - b["w"] / 2 and 250 < b["y"] < 1250 and 4 <= b["start"] < b["end"] <= 8.5, b
        view = next(x.view for x in shots if x.start <= b["start"] < x.end)
        if b["text"] == "Piston":  # the line follows it up and down
            ys = [q[2] for q in b["line"]]
            t, x, y = b["line"][len(b["line"]) // 2]
            assert max(ys) - min(ys) > 60 and abs(view.seen(m.parts[1].where(t), t)[1] - y) < 45
    busy = [(a, b) for i, a in enumerate(tags) for b in tags[i + 1:] if a["start"] < b["end"] - .01 and b["start"] < a["end"] - .01]
    assert not [1 for a, b in busy if abs(a["x"] - b["x"]) < (a["w"] + b["w"]) / 2 and abs(a["y"] - b["y"]) < (a["h"] + b["h"]) / 2], "labels on top of each other"


def test_every_machine_gets_the_same_size_and_keeps_moving_through_cuts():
    small = [{**p, "size": [q / 10 for q in p["size"][:2]] + (p["size"][2:] if p["shape"] in ("gear", "fan", "coil") else [q / 10 for q in p["size"][2:]]), "pos": [q / 10 for q in p.get("pos", [0, 0, 0])],
              "move": [q / 10 for q in p.get("move", [])], "points": [[q / 10 for q in w] for w in p.get("points", [])]} for p in PUMP]
    big, tiny = (machines.Machine({"parts": x, "flows": []}) for x in (PUMP, small))
    for a, b in zip(big.parts, tiny.parts):
        assert np.allclose(a.half, b.half, atol=1e-6) and np.allclose(a.where(1.3), b.where(1.3), atol=1e-6), a.shape
    dots = machines.Machine({"parts": PUMP, "flows": WATER}).flows[0].dots
    assert max(np.linalg.norm(p[0] - q[0]) for p, q in zip(dots(1.0), dots(1.0 + 1 / 30)) if p[2] == q[2] == 1) < .06  # slow enough to follow


def test_one_point_is_a_flash_that_goes_off_with_the_piston():
    piston = {"shape": "cylinder", "size": [.8, .7], "pos": [0, 1, 0], "move": [0, .7, 0], "speed": .9, "solid": True}
    m = machines.Machine({"parts": [piston], "flows": [{"points": [[0, 2, 0]], "speed": .9, "size": .8, "label": "Boom"}]})
    f, p = m.flashes[0], m.parts[0]
    assert not m.flows and m.named() == [f] and m.spot(f, 0) is f.at
    went = f.times(1, 6)
    assert len(went) == 5 and all(1 <= t < 6 for t in went)  # 0.9 a second, for 5 seconds
    for t in went:
        assert p.where(t)[2] == pytest.approx(p.at[2] + p.move[2], abs=1e-6)  # the piston is right at the top
        assert f.glow(t - .02) < .05 < .3 < f.glow(t + .001) < f.glow(t + .05) and f.glow(t + .6) < .05


def test_the_machine_is_described_once_and_labelled_where_its_named():
    script = Script.model_validate_json(Path("examples/car_engine.json").read_text())
    shown = [[p.label for p in sc.visual.parts if p.label] for sc in script.scenes]
    assert all(len(sc.visual.parts) == len(script.machine) for sc in script.scenes) and max(map(len, shown)) <= 2, shown
    assert shown[2] == ["Piston"] and shown[3] == ["Spark plug"] and "Crankshaft" in shown[4]
    assert director.can_film(script)
    broken = json.loads(Path("examples/car_engine.json").read_text())
    broken["machine"] = []
    with pytest.raises(ValidationError, match="needs the script's `machine`"):
        Script.model_validate(broken)


def test_a_machine_without_parts_or_words_doesnt_break_anything():
    s = machine_scene(0, 3, "One two three", parts=[{"shape": "sphere", "size": []}], flows=[{"points": [[0, 0, 0]]}])
    shots = act.plan_shots(act.make_takes([s]), [s])
    assert len(shots) == 1 and machines.labels(machines.Machine(s["visual"]), s, [shots[0].view], director.FONTS / "Fredoka-Bold.ttf") == []
    assert machines.Machine({"parts": [], "flows": WATER}).flows


def test_every_frame_is_filmed_exactly_once():
    scenes = [{"start": 0, "end": 2.45}, {"start": 2.45, "end": 5.0}, {"start": 7.5, "end": 9.05}]  # 5.0-7.5 is an animated page
    want = [*range(0, 300), *range(450, 543)]
    for n in (1, 3, 5):
        got = [f for k in range(1, n + 1) for a, b in act.stretches(scenes, 60, k, n) for f in range(a, b)]
        assert sorted(got) == want, n


def test_a_word_the_studio_doesnt_know_is_refused():
    with pytest.raises(ValidationError, match="'moonwalk' doesn't exist. Pick from: .*facepalm"):
        SceneVisual(layout="skit3d", headline="", actions=["point+moonwalk"])
    SceneVisual(layout="skit3d", headline="", actions=["phone+shrug", ""], holds=["phone", ""], state=["lights off@home"], shots=["two guy", "insert tree@home"])


# ----- sound -----
def test_every_sound_can_be_played():
    rng = np.random.default_rng(0)
    for name, layers in sound.EFFECTS.items():
        for rec, *_ in layers:
            x = sound.pick(rec, rng)
            assert x.shape[0] == 2 and np.isfinite(x).all() and np.abs(x).max() > .01, (name, rec)
    for name in Scene.model_fields["sfx"].annotation.__args__[0].__args__:
        assert name in sound.EFFECTS, name


@needs_ffmpeg
def test_the_mix_is_as_loud_as_other_shorts(tmp_path):
    t = np.arange(24000 * 2) / 24000
    voice = (.2 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > -.2)).astype(np.float32)
    out = sound.build([(.1, voice, -.8, "callcenter"), (2.4, voice, .8, "home")], [{"start": 0, "end": 2.3, "place": "callcenter"}, {"start": 2.3, "end": 5, "place": "home"}],
                      [(2.2, "crickets"), (4.5, "ding")], [(1.0, "cloth_*", -28, .2)], "funny", 5.0, tmp_path / "s.wav")
    level = sound.loudness(out)
    assert -15.5 < level["lufs"] < -12.5 and level["peak"] < -.5, level
    assert abs(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout) - 5) < .05


def test_a_dry_punchline_is_as_loud_as_the_shouting():
    t = np.arange(24000 * 2) / 24000
    talk = (np.sin(2 * np.pi * 400 * t) * (np.sin(2 * np.pi * 2 * t) > -.3)).astype(np.float32)
    out = [20 * np.log10(np.abs(x).max()) for x in sound._evened([.30 * talk, .25 * talk, .05 * talk], 24000)]
    assert max(out) - min(out) < 1.8 and out[0] > out[1] > out[2], out


# ----- voices -----
class Answer:
    def __init__(self, data, ok=True, code=200):
        self.data, self.ok, self.status_code = data, ok, code

    def json(self):
        return self.data


def lines(cfg):
    return [{"who": "guy", "text": "Help Desk.", "mood": "happy", "how": "", "preset": tts.preset(cfg, "casual")},
            {"who": "customer", "text": "It's *dead!* [boom]", "mood": "panicking", "how": "crying out", "preset": tts.preset(cfg, "friendly")}]


def test_google_voices_get_stage_directions(tmp_path, monkeypatch):
    cfg, sent = load_config(), []
    pcm = (np.sin(np.arange(24000)) * 9000).astype("<i2").tobytes()
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(voices.requests, "post", lambda url, **kw: sent.append((url, kw["json"])) or Answer(
        {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/L16;rate=24000", "data": base64.b64encode(pcm).decode()}}]}}]}))
    monkeypatch.setattr(align, "split", lambda audio, rate, texts: ([(0, 12000), (12000, 24000)], [.9, .9]))
    monkeypatch.setattr(tts, "say", lambda *a: pytest.fail("a local voice spoke"))
    got = voices.record(lines(cfg), cfg, tmp_path / "tts")
    assert len(got) == 2 and all(.3 < len(x) / voices.RATE < .6 for x in got)
    assert [p.suffix for p in (tmp_path / "recordings").iterdir()] == [".flac"]
    url, body = sent[0]
    said = body["contents"][0]["parts"]
    assert "tts" in url and [p["text"] for p in said] == ["Help Desk.", "It's dead!"]
    assert "crying out" in said[1]["speechMetadata"]["style"] and said[0]["speechMetadata"]["speaker"] == "guy"
    assert {x["speaker"] for x in body["generationConfig"]["speechConfig"]["multiSpeakerVoiceConfig"]["speakerVoiceConfigs"]} == {"guy", "customer"}


def test_local_voices_step_in_when_the_free_quota_is_used_up(tmp_path, monkeypatch):
    cfg, spoken = load_config(), []
    monkeypatch.setattr(gemini, "_out", set())
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(voices.requests, "post", lambda url, **kw: Answer({"error": {"message": "Quota exceeded: requests PerDay"}}, False, 429))
    monkeypatch.setattr(tts, "say", lambda text, preset, cache: spoken.append(preset["name"]) or np.ones(12000, np.float32) * .1)
    assert len(voices.record(lines(cfg), cfg, tmp_path)) == 2
    assert spoken == ["casual", "friendly"] and set(cfg["acting_voices"]["models"]) <= gemini._out


def test_a_line_that_was_misread_is_recorded_again(monkeypatch):
    cfg, takes = load_config(), []
    part = [{"who": "guy", "text": f"Line number {i}.", "how": "", "narrator": ""} for i in range(6)]
    monkeypatch.setattr(gemini, "_out", set())
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(voices, "_request", lambda model, *a: takes.append(model) or (hum(6, 100 * len(takes)), 24000))
    pieces = [(i * 24000, (i + 1) * 24000) for i in range(6)]
    marks = iter([[.9] * 5 + [.1], [.9] * 6])
    monkeypatch.setattr(align, "split", lambda *a: (pieces, next(marks)))
    got = voices.perform(part, cfg, voices.time.time() + 60)
    assert len(takes) == 2 and np.argmax(np.abs(np.fft.rfft(got[5][:24000]))) == 200 and all(x is not None for x in got)
    # misread every time: still better than a robotic voice
    takes.clear()
    monkeypatch.setattr(align, "split", lambda *a: (pieces, [.9] * 5 + [.1]))
    assert all(x is not None for x in voices.perform(part, cfg, voices.time.time() + 60)) and len(takes) == 4
    # half of it is wrong: no use
    monkeypatch.setattr(align, "split", lambda *a: (pieces, [.9] * 3 + [.1] * 3))
    assert voices.perform(part, cfg, voices.time.time() + 60) == [None] * 6


@needs_ffmpeg
def test_slow_lines_get_quicker_at_the_same_pitch():
    gap, text = np.zeros(int(24000 * .6), np.float32), "well that is a mug sir not a phone"
    slow = np.concatenate([hum(2), gap, hum(2)])
    out = voices.quicken(slow, text, "")
    assert len(slow) / 24000 == 4.6 and 3.5 < len(out) / 24000 < 3.8
    pause = [(b - a) / 24000 for a, b in voices._pauses(out)]
    assert len(pause) == 1 and .1 < pause[0] < .3
    assert np.argmax(np.abs(np.fft.rfft(out[:24000]))) == pytest.approx(220, abs=2)
    careful = voices.quicken(slow, text, "slow, a pause in the middle")
    assert len(out) < len(careful) < len(slow)
    assert len(voices.quicken(hum(1.5), "What?", "")) == 36000


# ----- all together -----
@needs_ffmpeg
def test_plan_and_final_cut(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(tts, "say", lambda text, preset, cache: (.1 * np.sin(np.linspace(0, 900, 6000 * len(text.split())))).astype(np.float32))
    cfg, script = load_config(), Script.model_validate_json(SAMPLE.read_text())
    script.scenes = script.scenes[:3]
    job = tmp_path / "job"
    data = director.plan(script, cfg["themes"][0], cfg, job)
    assert (job / "sound.wav").exists() and "DEAD!" in (job / "captions.ass").read_text()
    assert len(data["scenes"]) == 3 and data["flat"] == [] and json.loads((job / "job.json").read_text())["world"] == ["christmas"]
    n, half = round(data["seconds"] * 60), round(data["seconds"] * 30)
    for first, count in ((0, half), (half, n - half)):
        director._ff("-f", "lavfi", "-i", "color=c=navy:s=108x192:r=60", "-frames:v", str(count), "-pix_fmt", "yuv420p", str(job / "parts" / f"{first:05d}.mp4"))
    out = director.join(job, tmp_path / "v.mp4")
    got = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout)
    assert abs(got - data["seconds"]) < .1
    (job / "parts" / f"{half:05d}.mp4").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        director.join(job, tmp_path / "v2.mp4")
