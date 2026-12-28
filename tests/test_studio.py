"""The 3D studio: acting, camera, captions, sound, voices, and putting the pieces together. Almost all of it without Blender."""
import base64
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
from pydantic import ValidationError

from content_agent import align, gemini, scenes3d, sound, tts, voices
from content_agent.config import load_config
from content_agent.scenes import SceneVisual
from content_agent.scenes3d import Set3D
from content_agent.script import Scene, Script
from content_agent.studio import act, director, machines, moods, things

SAMPLE = Path("examples/helpdesk_christmas.json")
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
needs_blender = pytest.mark.skipif(not director.blender(), reason="needs a Python with Blender (BLENDER_PYTHON)")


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
    tree = shots[1:]
    assert shots[0].kind == "closeup" and {s.kind for s in tree} == {"insert"}
    assert [s.lit for s in tree] == [True, False, True, False, True, False] and tree[-1].end - tree[-1].start > .4  # on, a flicker, and out for good
    assert all(a.end == b.start and a.zoom[1] == b.zoom[0] for a, b in zip(tree, tree[1:]))  # one take: the camera doesn't jump
    cues, foley = director._noises(act.make_takes([scene(0, 3)]), shots)
    assert [at for at, name in cues if name == "lights_out"] == [tree[-1].start] and [name for _, name, *_ in foley].count("snap_*") == 2


# ----- the things a joke is about -----
def test_everything_in_the_prop_box_can_be_built():
    built = Path("content_agent/studio/props.py").read_text()
    names = re.sub(r"\s", "", re.search(r"for f in \((.*?)\)}", built, re.S).group(1)).split(",")
    assert sorted(names) == sorted(things.PROPS) and all(f"\ndef {n}(g, say, c):" in built for n in names)
    assert set(things.IN_HAND) | set(things.THICK) | set(things.LIES) | set(things.SOUND) <= set(things.PROPS)
    assert "suitcase" in scenes3d.GUIDE and "{props}" not in scenes3d.GUIDE


def test_forty_ducks_are_a_heap_and_nothing_is_inside_something_else():
    assert things.thing("duck:#ff5aa0*40") == ("duck", "#ff5aa0", 40) and things.thing("box:FRAGILE") == ("box", "FRAGILE", 1)
    for place in act.MARKS:
        take = act.make_takes([scene(0, 3, setting3d=place, props=["duck*40"])])[0]
        ducks = take.props[0].spots
        assert len(ducks) == 40 and take.fresh == "duck" and take.props[0].landed == 0  # it's the first scene: they were there all along
        xyz = np.array([q[:3] for q in ducks])
        far = np.linalg.norm(xyz[:, None] - xyz[None], axis=2) + np.eye(40) * 9
        assert far.min() > .3 * things.PROPS["duck"] and np.abs(xyz[:, 0]).max() < 1.3, (place, far.min())
        assert .5 < xyz[:, 2].max() - xyz[:, 2].min() + things.PROPS["duck"] < 1.3, place  # a real heap, but nobody disappears behind it
    assert act.make_takes([scene(0, 3, props=["duck*40"])])[0].props[0].spots == act.make_takes([scene(0, 3, props=["duck*40"])])[0].props[0].spots  # the same on every computer


def test_a_new_thing_falls_in_and_stays_until_its_gone():
    takes = act.make_takes([scene(0, 2, setting3d="home"), scene(2, 4, setting3d="home", props=["duck*12"]), scene(4, 6, setting3d="office", props=["dog"]), scene(6, 8, setting3d="home"),
                            scene(8, 10, setting3d="home", props=["duck*12", "cake"]), scene(10, 12, setting3d="home", props=["none"])])
    there = [[p.name for p in t.props] for t in takes]
    assert there == [[], ["duck"], ["dog"], ["duck"], ["duck", "cake"], []]
    ducks = takes[1].props[0]
    assert takes[3].props[0] is ducks is takes[4].props[0] and 2.4 < min(q[5] for q in ducks.spots) < ducks.landed < 3.8  # one after the other
    assert takes[2].props[0].landed == 0 and 8.4 < takes[4].props[1].landed < 9  # another room: the dog just sits there. The cake drops in
    (x, y, z), _, _ = ducks.at(ducks.spots[-1], ducks.landed - .4)
    assert z > ducks.spots[-1][2] + .7 and ducks.at(ducks.spots[-1], 9)[0] == ducks.spots[-1][:3]
    heard = [name for _, name, *_ in director._noises(takes, act.plan_shots(takes, [scene(0, 2)] * 6))[1]]
    assert "squeak" in heard and heard.count("put_*") >= 12


def test_a_list_of_things_comes_down_one_per_word():
    s = {**scene(2, 5.4, "mom", setting3d="home", cast=["kid", "mom"], props=["dishes", "laundry", "dog"], shots=["medium mom", "two kid"]), "words": words("Ten dollars. Plus dishes, laundry, and the *dog.*")}
    first = scene(0, 2, "mom", setting3d="home", cast=["kid", "mom"])
    takes = act.make_takes([first, s, scene(5.4, 7, "mom", setting3d="home", cast=["kid", "mom"], props=["dishes", "laundry", "dog", "washer"])])
    lands = {p.name: p.landed for p in takes[2].props}
    said = {w["w"].lower().strip(".,"): 2 + w["s"] for w in s["words"]}
    assert all(0 < lands[n] - said[n] < .2 for n in ("dishes", "laundry", "dog")) and 5.8 < lands["washer"] < 6.2
    spots = [p.spots[0] for p in takes[2].props if p.name != "washer"]
    assert all(abs(a[0] - b[0]) > .4 for a in spots for b in spots if a is not b) and all(q[1] < -.3 for q in spots)  # in a row at their feet
    shots = act.plan_shots(takes, [first, s, first])
    cut = next(x for x in shots if x.scene == 1 and x.kind == "two")
    assert .2 < lands["dishes"] - cut.start < .9 and cut.end == 5.4  # we're there before the first one lands, and watch all three
    assert [round(at, 2) for x in shots for at, _ in x.bumps] == [round(lands["washer"], 2)]  # only the washing machine shakes the picture
    kid = act.Performance(takes[1].members[0], takes[1])
    calm = act.Performance(takes[0].members[0], takes[0])
    t = lands["dog"] - 2
    assert kid.at(t + .13)[0]["bob"] > calm.at(.9)[0]["bob"] + .03 and kid.at(t + .3)[1]["gz"] < -.3  # a hop, and a look down at it


def test_we_cut_to_a_thing_on_the_word_that_names_it():
    s = {**scene(0, 3, props=["duck*40"], setting3d="home", cast=["mom", "kid"], moods=["panicking", "happy"]), "speaker": "mom"}
    s["words"] = words("Why are there forty ducks on our porch today")
    shots = shots_of(s)
    assert [(x.kind, x.on) for x in shots] == [("two", "mom"), ("insert", "duck")]
    assert abs(shots[1].start - s["words"][4]["s"]) < .08
    s["visual"]["shots"] = ["medium mom", "insert duck", "closeup kid"]
    assert abs(shots_of(s)[1].start - s["words"][4]["s"]) < .08


def test_a_thing_knows_its_other_names():
    def at(name, text):
        return (things.said(name, words(text)) or {}).get("w")

    assert at("battery", "It needs two batteries!") == "batteries!" and at("box", "Forty boxes?") == "boxes?" and at("robot_butler", "Meet my butler.") == "butler."
    assert at("trash", "I take out the garbage") == "garbage" and at("trash", "Garbage day. I take out the trash.") == "trash." and at("duck", "I love my dog") is None
    assert set(things.ALSO) <= set(things.PROPS)


def test_two_hands_stay_on_a_big_thing_and_the_words_go_under_it():
    take = act.make_takes([scene(0, 3, holds=["duck", "phone"], actions=["wave+show", "wave"])])[0]
    guy, bot = (act.Performance(m, take) for m in take.members)
    assert guy._pose("happy", True, 0) == "hold" or guy._pose("happy", True, 0) == "show"
    assert guy._pose("happy", True, 1) == "show" and bot._pose("happy", False, 0) == "wave"
    scr = Script(title="x", music_mood="funny", sources_needed=[], scenes=[Scene(narration="Look at this", speaker="guy", visual=SceneVisual(layout="skit3d", headline="", cast=["guy"], holds=["duck"]))])
    s = {"index": 0, "start": 0, "end": 3, "words": words("Look at this"), "visual": scr.scenes[0].visual.model_dump(), "solid": True, "low": [(0, .3)]}
    out = director.captions(scr, [s], Path("media/test-low.ass"))
    text = out.read_text()
    out.unlink()
    assert f"pos(540,{director.LOW_Y})" in text and f"pos(540,{director.WORD_Y})" in text


def test_a_script_can_only_use_things_that_exist_and_look_at_things_that_are_there():
    def script(*visuals, **more):
        return Script(title="x", music_mood="funny", sources_needed=[], scenes=[Scene(narration="Hi", speaker="guy", visual=SceneVisual(layout="skit3d", headline="", cast=["guy"], **v)) for v in visuals], **more)

    with pytest.raises(ValidationError, match="scene 1: we have no prop 'unicorn'. Pick from: .*duck"):
        script({"props": ["unicorn*3"]})
    with pytest.raises(ValidationError, match="scene 2: 'insert duck' can't be filmed"):
        script({"props": ["duck*3"], "setting3d": "home"}, {"setting3d": "office", "shots": ["insert duck"]})
    script({"props": ["duck*3"], "setting3d": "home"}, {"setting3d": "office", "shots": ["insert duck@home", "insert tree@home"]}, {"holds": ["tablet:4%"], "shots": ["insert tablet"]})
    own = {"name": "unicorn", "parts": [{"shape": "sphere", "size": [1]}], "size": .8}
    assert script({"props": ["unicorn*3"], "holds": ["unicorn"], "shots": ["insert unicorn"]}, things=[own]).things[0].size == .8


def test_a_tall_machine_fills_the_picture_and_still_fits():
    def shown(wide, high):
        m = machines.Machine({"parts": [{"shape": "box", "at": [0, 0, 0], "size": [wide, high, 1], "label": "body"}]})
        view = machines.views(m, {"index": 1, "start": 0.0, "end": 2.0, "visual": {"camera": "push_in"}, "words": []}, lambda n, on=None: [0.0, 2.0], whole=True)[0]
        seen = np.array([view.seen(c, 1.9) for c in m.parts[0].corners()])
        return seen.min(0), seen.max(0)

    (left, top), (right, bottom) = shown(3, 6)
    assert bottom - top > 1000 and top > 150 and bottom < 1500 and left > 100 and right < 980
    (left, _), (right, _) = shown(6, 2.5)  # a wide one has no room to come closer
    assert right - left > 850 and left > 0 and right < 1080


def test_the_fridge_is_in_the_kitchen():
    def script(**v):
        return Script(title="x", music_mood="funny", sources_needed=[], scenes=[Scene(narration="Hi", speaker="mom", visual=SceneVisual(layout="skit3d", headline="", cast=["mom"], **v))])

    script(setting3d="kitchen", state=["fridge open"], shots=["insert fridge", "insert stove", "insert sink", "insert table"])
    script(setting3d="home", state=["fridge empty@kitchen"], shots=["insert fridge@kitchen"])
    with pytest.raises(ValidationError, match="needs setting3d kitchen"):
        script(setting3d="home", state=["fridge open"])
    with pytest.raises(ValidationError, match="can't be filmed"):
        script(setting3d="home", shots=["insert stove"])


def test_every_room_is_known_everywhere():
    """A room needs a place for people to stand, its own echo, and its furniture's files with a licence."""
    root = Path(__file__).resolve().parents[1]
    rooms = set(get_args(Set3D))
    assert rooms == set(act.MARKS)
    sets = (root / "content_agent/studio/sets.py").read_text()
    assert rooms == set(re.findall(r'"(\w+)": \w+', sets.split("\nSETS = ")[1].splitlines()[0]))
    used = set(re.findall(r'"kitchen/(\w+)"', sets)) | set(re.findall(r'"((?:food|pan|pot|jar|dish|paper|cutting|ketchup|mustard|bowl)\w*)", -?[.\d]', sets))
    folder = root / "assets/models/kitchen"
    assert used >= {"fridge_A", "stove_multi", "food_dinner"}
    for name in used:
        assert (folder / f"{name}.gltf").exists() and (folder / f"{name}.bin").exists(), name
    assert {f.stem for f in folder.glob("*.gltf")} == used, "a model nobody uses"
    assert "CC0" in (root / "assets/models/LICENSES.md").read_text()


@needs_blender
def test_the_kitchen_can_be_filmed(tmp_path):
    scenes = [{"start": 0.0, "end": 2.0, "speaker": "mom", "words": words("one two three"), "visual": SceneVisual(layout="skit3d", headline="", setting3d="kitchen", cast=["mom", "kid"], moods=["happy", "sad"],
                                                                                                                   state=["fridge open"], shots=["insert fridge"]).model_dump()}]
    (tmp_path / "job.json").write_text(json.dumps({"scenes": scenes, "size": [90, 160], "out": [90, 160], "samples": 1}))
    shoot = str(Path(__file__).resolve().parents[1] / "content_agent/studio/shoot.py")
    run = subprocess.run([director.blender(), shoot, str(tmp_path / "job.json"), str(tmp_path / "shot.jpg"), "--stills", "shots"], capture_output=True, text=True)
    assert list(tmp_path.glob("shot*.jpg")), run.stderr[-1500:]


def test_the_mouth_closes_when_the_line_is_over():
    w = words("That is it")
    assert act.mouth(w, w[-1]["e"] - .05, .8)[0] > 0 and act.mouth(w, w[-1]["e"] + .08, .8) == (0, 0)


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


def test_a_facepalm_shuts_the_eyes_and_then_looks_at_us():
    s = {**scene(0, 2, cast=["bot"], moods=["deadpan"], actions=["facepalm"], setting3d="home"), "words": []}
    take = act.make_takes([s])[0]
    (before, shut), (after, eyes) = (act.Performance(take.members[0], take).at(t) for t in (.8, 1.9))
    assert shut["open"] < .1 and eyes["open"] > .3 and before["nod"] > after["nod"] + 3 and min(before["reach"], after["reach"]) > .25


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


def test_a_fast_swing_never_looks_past_the_end_of_the_backdrop():
    for i in (0, 1):  # from the left, from the right
        s = {**machine_scene(4, 6.5, "Water comes in here", camera="whip"), "index": i}
        view = act.plan_shots(act.make_takes([s]), [s])[0].view
        spots = [view.camera(4 + k / 60) for k in range(30)]
        turn = [float(np.degrees(np.arctan2(at[0] - aim[0], aim[1] - at[1]))) for at, aim, _ in spots]
        assert view.whip and 50 < abs(turn[0]) < 62 and abs(turn[-1]) < 22 and turn[0] * turn[-1] > 0, turn


def test_a_shared_word_belongs_to_the_part_thats_said_most_fully():
    def said(text, *labels):
        return [q for q, h in machines.mentioned(labels, text.split()).items() if h]

    assert said("A fan blows the cold air over it", "Cold coil", "Cold air", "Fan") == ["Cold air", "Fan"]
    assert said("The hot coil warms the cold air", "Cold coil", "Hot coil", "Cold air") == ["Hot coil", "Cold air"]
    assert said("It breathes in air and a mist of fuel.", "Air and fuel", "Piston") == ["Air and fuel"]
    assert said("It doesn't make cold", "Cold coil", "Cold air") == ["Cold coil"] and said("Nothing here", "", "Fan") == []


def test_every_sentence_about_a_machine_gets_its_own_framing():
    script, at, scenes = Script.model_validate_json(Path("examples/car_engine.json").read_text()), 0.0, []
    for i, sc in enumerate(script.scenes):
        said = [w for w in sc.narration.replace("*", "").split() if not w.startswith("[")]
        words = [{"w": w, "s": round(.1 + .22 * k, 2), "e": round(.30 + .22 * k, 2)} for k, w in enumerate(said)]
        scenes.append({"start": at, "end": at + words[-1]["e"] + .7, "index": i, "speaker": "narrator", "words": words, "visual": sc.visual.model_dump()})
        at = scenes[-1]["end"]
    shots = act.plan_shots(act.make_takes(scenes), scenes)
    assert [x.view.about for x in shots] == ["", "Air and fuel", "Piston", "Spark plug", "", "Crankshaft", "Exhaust", ""]  # all of it only where we need to find our way
    assert abs(shots[5].start - scenes[4]["start"] - next(w["s"] for w in scenes[4]["words"] if w["w"].startswith("crankshaft"))) < .06  # cut on its word
    for a, b in zip(shots, shots[1:]):  # never the same picture twice in a row
        (p, _, _), (r, s, _) = a.view.camera(a.end - .01), b.view.camera(b.start + .01)
        assert np.linalg.norm(p - r) > .5, (a.view.about, b.view.about)
    for x in shots:
        s = scenes[x.scene]
        m = machines.Machine(s["visual"])
        tags = [b for b in machines.labels(m, {**s, "index": x.scene}, [x.view], director.FONTS / "Fredoka-Bold.ttf")]
        assert x.view.about == "" or [b["text"] for b in tags] == [x.view.about], (x.view.about, tags)
        for b in tags:
            assert all(20 < px < 1060 and 200 < py < 1300 for _, px, py in b["line"]), (b["text"], b["line"][0], b["line"][-1])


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
    asked = {*Scene.model_fields["sfx"].annotation.__args__[0].__args__, *re.findall(r"\[([a-z_]+)\]", scenes3d.GUIDE.split("In the `visual`")[0])}
    assert {"buzzer", "crickets", "door"} <= asked <= set(sound.EFFECTS), asked - set(sound.EFFECTS)
    for family in ("pop_*", "cloth_*", "whoosh_*", "click_*", "thud_*"):  # another version of a sound is never suddenly weaker
        loud = [sound._loud(sound.pick(family, rng)) for _ in range(12)]
        assert max(loud) - min(loud) < .5, (family, loud)


@needs_ffmpeg
@pytest.mark.parametrize("last", ["facepalm", "washer", "look"])
def test_a_silent_ending_is_never_really_silent(last, tmp_path):
    says = scene(0, 2.4, setting3d="home")
    quiet = {**scene(2.4, 4.6, setting3d="home", moods=["smug", "deadpan"], actions=["", "facepalm" if last == "facepalm" else ""], props=["washer"] if last == "washer" else []), "words": []}
    takes = act.make_takes([says, quiet])
    hit, hush = director._ending(takes, 4.6)
    assert 3 < hit <= 4.1 and hush == (last != "look") and director._ending(takes[:1], 2.4) is None
    talk = (.3 * np.sin(2 * np.pi * 300 * np.arange(24000 * 2) / 24000)).astype(np.float32)
    cues, foley = director._noises(takes, act.plan_shots(takes, [says, quiet]))
    assert last != "facepalm" or [f for f in foley if f[1] in ("slap", "clank") and 2.4 < f[0] < 2.9]
    out = sound.build([(.07, talk, 0, "home")], [{"start": 0, "end": 4.6, "place": "home"}], cues, foley, "funny", 4.6, tmp_path / "s.wav", ending=(hit, hush))
    raw = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "f32le", "-ac", "1", "-ar", "8000", "-"], capture_output=True).stdout, np.float32)
    loud = [20 * np.log10(np.sqrt(np.mean(raw[int(t * 8000):int((t + .1) * 8000)] ** 2)) + 1e-9) for t in np.arange(2.5, 4.5, .1)]
    still = max(len(run) for run in "".join("." if x < -34 else "X" for x in loud).split("X"))
    assert max(loud) > -22 and still <= 9, [round(x) for x in loud]  # a beat, then something happens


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


def test_filming_again_uses_the_recordings_we_already_have(tmp_path, monkeypatch):
    cfg, asked = load_config(), []
    part = [{"who": "guy", "text": f"Line number {i}.", "how": "", "narrator": ""} for i in range(6)]
    monkeypatch.setattr(gemini, "_out", set())
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(voices, "_request", lambda model, *a: asked.append(model) or (hum(6, 200), 24000))
    pieces, right = [(i * 24000, (i + 1) * 24000) for i in range(6)], [True]
    monkeypatch.setattr(align, "split", lambda *a: (pieces, [.9] * 6 if right[0] else [.1] * 6))
    assert all(x is not None for x in voices.perform(part, cfg, voices.time.time() + 60, tmp_path)) and len(asked) == 1
    assert [q.name for q in tmp_path.iterdir()] == [f"guy-{asked[0]}.flac"]
    assert all(x is not None for x in voices.perform(part, cfg, voices.time.time() + 60, tmp_path)) and len(asked) == 1  # no new request
    right[0] = False  # the script has changed since: what's recorded are other words
    voices.perform(part, cfg, voices.time.time() + 60, tmp_path)
    assert len(asked) > 1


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


def test_a_machine_is_heard():
    from content_agent import sound
    from content_agent.studio import director, machines

    block = {"shape": "box", "size": [2, 3, 2], "label": "Block"}
    piston = {"shape": "cylinder", "size": [.8, .7], "solid": True, "move": [0, .7, 0], "speed": .9, "label": "Piston"}
    air, water, bare = ({"label": n, "points": [[-2, 1, 0], [-1, 1, 0], [0, .5, 0]]} for n in ("Air and fuel", "Cold water", ""))
    spark, blast = ({"points": [[0, 1, 0]], "size": s, "speed": .9} for s in (.2, 1.2))

    def heard(flows, tags=(), parts=(block, piston)):
        return director._running(machines.Machine({"parts": list(parts), "flows": flows}), {"start": 2.0, "end": 5.0}, list(tags))

    a = heard([air, water], [{"text": "Air and fuel", "start": 3.0}, {"text": "Cold water", "start": 3.6}])
    assert [(round(t, 2), k) for t, k, *_ in a if k != "knock"] == [(2.88, "rush"), (3.48, "gurgle")], "each starts as its name comes up"
    assert sum(k == "knock" for _, k, *_ in a) in (5, 6) and all(2 <= t < 5 for t, *_ in a), "the piston knocks twice a turn"
    assert [(k, db) for _, k, db, _ in heard([bare], parts=[block])] == [("rush", -18)], "what has no name is heard softly"
    (first, k1, loud, _), (_, k2, softer, _), *_ = [x for x in heard([blast]) if x[1] != "knock"]
    assert k1 == k2 == "bang" and softer < loud and any(abs(first - t) < 1e-6 for t in machines.Machine({"parts": [block], "flows": [blast]}).flashes[0].times(2, 5))
    assert {k for _, k, *_ in heard([spark])} == {"zap", "knock"}
    for name in ("zap", "bang", "knock", *director.FLOWS):
        x = sound.load(name)
        assert x.shape[0] == 2 and .1 < x.shape[1] / sound.SR < 1.6 and abs(x[:, -1]).max() < .03, name


def test_only_the_sound_in_a_sound_file_is_played():
    """Google's recordings are wav files with a signed note at the end. Played as sound, that note is a loud hiss."""
    from content_agent import voices

    said = (np.sin(np.arange(4800) / 9) * 9000).astype("<i2")
    note = np.random.default_rng(1).integers(0, 256, 7708, dtype=np.uint8).tobytes()
    chunk = lambda name, body: name + len(body).to_bytes(4, "little") + body + b"\0" * (len(body) % 2)  # noqa: E731
    form = b"\1\0\1\0" + (24000).to_bytes(4, "little") + (48000).to_bytes(4, "little") + b"\2\0\x10\0"
    body = b"WAVE" + chunk(b"fmt ", form) + chunk(b"LIST", b"odd") + chunk(b"data", said.tobytes()) + chunk(b"C2PA", note)
    got, rate = voices._sound(b"RIFF" + len(body).to_bytes(4, "little") + body, "audio/wav")
    assert rate == 24000 and np.allclose(got * 32768, said)
    got, rate = voices._sound(said.tobytes(), "audio/L16;codec=pcm;rate=16000")
    assert rate == 16000 and np.allclose(got * 32768, said)
    still_going = b"RIFF\xff\xff\xff\xffWAVE" + chunk(b"fmt ", form) + b"data\xff\xff\xff\xff" + said.tobytes()
    assert np.allclose(voices._sound(still_going, "")[0] * 32768, said), "a file whose length wasn't known when it was started"
    with pytest.raises(RuntimeError, match="don't know"):
        voices._sound(b"RIFF" + b"\0" * 4 + b"WAVE" + chunk(b"fmt ", b"\3\0\2\0" + form[4:]) + chunk(b"data", b"\0" * 8), "")


def test_the_kids_high_voice_is_understood_too():
    """The model only knows grown-ups. A voice that's as high as a kid's is matched by letting it sound a bit deeper."""
    ways = align.TRIES
    assert ways[0][3] < 1 and any(w[3] == 1 for w in ways) and all(.7 < w[3] <= 1 for w in ways)
    heard = {}

    class Hears:  # finds two words, .5 s each, in what it's played
        def lookup_word(self, w):
            return "AH"

    def hear(d, pcm, names):
        heard["long"] = len(pcm) / 2 / 16000
        return [(n, 100 + 50 * k, 150 + 50 * k) for k, n in enumerate(names)]

    old, align._hear = align._hear, hear
    try:
        got = align._match(Hears(), np.zeros(24000 * 2, np.float32), 24000, ["a", "b"], .1, .2, 0, .8)
    finally:
        align._hear = old
    assert abs(heard["long"] - (2 / .8 + .3)) < .01, "played slower, so it takes longer"
    assert [(a, b) for a, b, _ in got] == [(.72, 1.12), (1.12, 1.52)], "and the times are those of the real recording"


def test_we_watch_a_listeners_face_fall():
    line = "Number one most *leaked.* Make it long. Make it unique."
    s = scene(0, 3.4, "bot", moods=["sad", "deadpan"], shots=["medium bot", "closeup guy", "over bot"])
    s["words"] = [{"w": w.strip("*"), "s": .1 + i * .3, "e": .1 + i * .3 + .25, **({"key": 1} if "*" in w else {})} for i, w in enumerate(line.split())]
    before = scene(-2, 0, moods=["laughing", "deadpan"])
    takes = act.make_takes([before, s])
    assert abs(act.heard(takes[1]) - 1.33) < .01  # after "leaked"
    shots = act.plan_shots(takes, [before, s])
    guy, look = takes[1].members[0], next(q for q in shots if (q.kind, q.on, q.scene) == ("closeup", "guy", 1))
    assert look.start + .1 < guy.turn < look.end - .4
    face = act.Performance(guy, takes[1])
    first, last = (face.at(t)[1] for t in (look.start + .05, look.end - .05))
    assert first["arc"] > .6 and last["arc"] < .2, (first["arc"], last["arc"])  # still laughing when we cut to them, not anymore when we leave


def test_the_automatic_camera_mixes_close_ups_faces_and_side_shots():
    lines = [scene(i * 1.8, i * 1.8 + 1.8, ("guy", "bot")[i % 2]) for i in range(10)]
    shots = shots_of(*lines)
    kinds = [s.kind for s in shots]
    assert .2 <= kinds.count("closeup") / len(kinds) <= .6 and {"two", "over", "medium"} <= set(kinds), kinds
    assert all((a.kind, a.on) != (b.kind, b.on) for a, b in zip(shots, shots[1:]))
    assert all(s.on == lines[s.scene]["speaker"] for s in shots if s.kind in ("closeup", "medium"))


# ----- in Blender -----
LOOK = """
import json, math, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from content_agent.studio import props, sets, shapes, things
from content_agent.studio.sets import Vector
from content_agent.studio.shoot import Studio
s, out = Studio(json.load(open(sys.argv[2]))), []
s._render = lambda box: np.zeros((s.h, s.w, 3), np.uint8)
for shot in s.shots:
    s.start_shot(shot)
    take, t = s.takes[shot.scene], (shot.start + shot.end) / 2
    s._pose(take, t)
    for m in take.members:
        f = s._person(m.who, take.setting)
        holds = bool(m.holds) and things.thing(m.holds)[0] == shot.on
        if m.sign:
            g = s._sign(f, m.sign)
            o = next(o for o in sets._all(g) if o.type == "MESH")
            x, y = s._screen([o])
            face, to = (g.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized(), (s.cam.matrix_world.translation - g.matrix_world.translation).normalized()
            z = max(shot.zoom)
            box = [.5 + (v / s.w - .5) * z for v in (x.min(), x.max())] + [.43 + (v / s.h - .43) * z for v in (y.min(), y.max())]
            out.append(dict(shot=[shot.kind, shot.on], who=m.who, sign=m.sign, titled=shot.titled, there=not o.hide_render, box=[round(float(v), 3) for v in box], off=round(math.degrees(face.angle(to)))))
        if holds:
            g = s._thing(f, m.holds)[0]
            x, y = s._screen([next(o for o in sets._all(g) if o.type == "MESH")])
            face, to = (g.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized(), (s.cam.matrix_world.translation - g.matrix_world.translation).normalized()
            out.append(dict(shot=[shot.kind, shot.on], holder=any(not o.hide_render for o in sets._all(f.root) if o.type == "MESH"),
                            middle=[round(float(x.min() + x.max()) / 2 / s.w, 2), round(float(y.min() + y.max()) / 2 / s.h, 2)], off=round(math.degrees(face.angle(to)))))
    if shot.kind == "over":
        faces = sorted([round(float(v) / s.w, 3) for v in (x.min(), x.max())] for x, _ in (s._screen([o for o in s._person(m.who, take.setting).head.children if o.name.startswith("skull")]) for m in take.members))
        out.append(dict(shot=[shot.kind, shot.on], faces=faces))
for name, how in (("trophy", "#1"), ("balloon", "#e0322b"), ("box", "FREE")):  # words, a colour, words
    props.make(name, how)
out.append(dict(colors=[shapes.channels(c) for c in ("#ff8000", "#f80", "red", "#12345")]))
for held in (*things.HANDS, "gift:red", "gift:#0af", "tablet:4%", "duck:#ff5aa0"):  # everything a script may put in someone's hands
    assert s._thing(s._person("guy", "street"), held)[0]
tall = [sets.text(w, .2, "#ffffff") for w in ("H", "W4N")]
out.append(dict(tall=[round(o.dimensions.y, 4) for o in tall], sides=[len({q.material_index for q in o.data.polygons}) for o in tall]))
print("LOOK" + json.dumps(out))
"""


@needs_blender
def test_signs_fit_the_picture_and_whoever_holds_the_thing_stays_in_it(tmp_path):
    pairs = [(("guy", "customer"), ("MORTGAGE: 29 YEARS LEFT|blue", "$3|green")), (("bot", "boss"), ("BATTERY 4% LEFT|yellow", "PASSWORDPASSWORD|red")), (("mom", "kid"), ("4%|red", "CREDIT CARD DEBT: $12,482|red"))]
    scenes, t = [], 0.0
    for (a, b), signs in pairs:
        what = "card" if a == "bot" else "phone"
        for k, shots in enumerate(([f"medium {a}", "two"], [f"closeup {a}", f"closeup {b}", f"medium {b}"], [f"low {a}", f"low {b}", "wide"], [f"over {a}", f"over {b}", f"insert {what}"])):
            v = SceneVisual(layout="skit3d", headline="Everyone sees your *bill*" if not scenes else "", setting3d="street", cast=[a, b], moods=["happy", "happy"], signs=list(signs), holds=[what, ""] if k == 3 else [], shots=shots)
            scenes.append({"start": t, "end": t + 3.6, "speaker": a, "words": words("one two three four five"), "visual": v.model_dump()})
            t += 3.6
    (tmp_path / "look.py").write_text(LOOK)
    (tmp_path / "job.json").write_text(json.dumps({"scenes": scenes, "size": [360, 640]}))
    run = subprocess.run([director.blender(), str(tmp_path / "look.py"), str(Path(__file__).resolve().parents[1]), str(tmp_path / "job.json")], capture_output=True, text=True)
    assert "LOOK" in run.stdout, run.stderr[-1500:]
    seen = json.loads(run.stdout.split("LOOK")[1].splitlines()[0])
    signs = [q for q in seen if q.get("there")]
    assert len(signs) > 30 and {q["shot"][0] for q in signs} == {"medium", "two", "closeup", "low", "wide", "over"}
    cut = [q for q in signs if not (-.005 <= q["box"][0] and q["box"][1] <= 1.005 and q["box"][2] >= (.205 if q["titled"] else -.005))]
    assert not cut, cut
    assert max(q["off"] for q in signs) < 25, [q for q in signs if q["off"] >= 25]  # you look at the front, also from below or from the side
    assert next(q["colors"] for q in seen if "colors" in q) == [[255, 128, 0], [255, 136, 0], [154, 163, 176], [154, 163, 176]]  # a typo is grey
    letters = next(q for q in seen if "tall" in q)
    assert letters["tall"][1] < letters["tall"][0] * 1.03 and letters["sides"] == [2, 2], letters  # no spikes on a W or a 4, darker sides
    faces = [q["faces"] for q in seen if "faces" in q]
    assert len(faces) == 6 and all(-.06 < a[0] and b[1] < 1.06 and a[1] - b[0] < .08 for a, b in faces), faces  # both heads, next to each other
    held = [q for q in seen if "holder" in q]
    assert len(held) == 3 and all(q["holder"] for q in held)
    assert all(.38 < q["middle"][0] < .62 and .25 < q["middle"][1] < .60 and q["off"] < 35 for q in held), held  # held up, in the middle, its front to us


EDGE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from content_agent.studio.shoot import Studio
s, worst = Studio(json.load(open(sys.argv[2]))), 0
for shot in s.shots:
    s.start_shot(shot)
    s._pose(s.takes[shot.scene], shot.start + (shot.end - shot.start) * .75)
    x0, y0, x1, y1 = s._box()
    new, old = s._render((x0, y0, x1, y1)).astype(float), s.plate[y0:y1, x0:x1].astype(float)
    if y0:
        worst = max(worst, abs((new[:4] - old[:4]).mean(-1).mean(0)).mean())
    if x0:
        worst = max(worst, abs((new[:, :4] - old[:, :4]).mean(-1).mean(1)).mean())
print("EDGE" + str(float(worst)))
"""


@needs_blender
def test_no_edge_shows_around_the_part_thats_drawn_again(tmp_path):
    """The background is drawn once per shot, with everyone's shadow: it has to be the shadow they have for most of it."""
    v = SceneVisual(layout="skit3d", headline="", setting3d="home", cast=["boss", "bot"], moods=["happy", "happy"], shots=["closeup bot", "medium boss"])
    scenes = [{"start": 0.0, "end": 3.0, "speaker": "bot", "words": words("one two three"), "visual": v.model_dump()}]
    (tmp_path / "edge.py").write_text(EDGE)
    (tmp_path / "job.json").write_text(json.dumps({"scenes": scenes, "size": [180, 320]}))
    run = subprocess.run([director.blender(), str(tmp_path / "edge.py"), str(Path(__file__).resolve().parents[1]), str(tmp_path / "job.json")], capture_output=True, text=True)
    assert "EDGE" in run.stdout, run.stderr[-1500:]
    assert float(run.stdout.split("EDGE")[1].split()[0]) < 7
