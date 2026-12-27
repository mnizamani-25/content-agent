"""Films a skit: builds the sets and the cast, moves them, and writes the frames. Runs inside Blender's Python:

    python shoot.py job.json parts/                    films everything (no sound)
    python shoot.py job.json parts/ --part 2/5         only the second fifth, so several computers can share the work
    python shoot.py job.json shot.jpg --stills shots   a picture of every shot (or of these moments: 0.8,2.4)

Files in parts/ are named after the number of their first frame, so they fall into place when they're joined.

The set is drawn once per shot; after that only the area around the characters is drawn again for every frame.
The slow zooms, shakes and whips move the finished picture, so they're smooth at 60 frames per second.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from content_agent.studio import act, cast, machines, props, sets, shapes, things, workshop  # noqa: E402

FACE_LINE = {"closeup": .42, "medium": .38, "two": .40, "low": .38, "wide": .44, "over": .40, "insert": .47}  # how far down the picture the face is
LENS = {"closeup": 78, "medium": 58, "two": 50, "low": 42, "wide": 34, "over": 58, "insert": 70}
STOP = {"closeup": 1.8, "medium": 3.2, "two": 4.5, "low": 4, "wide": 8, "over": 2.0, "insert": 2.2}
SIGN = {"red": "#ff4d5e", "green": "#22b573", "yellow": "#f2a51f", "blue": "#3f7cf0", "purple": "#8a5cf0", "grey": "#5b6472"}


def show(o, on: bool) -> None:
    for x in sets._all(o):
        x.hide_render = not on


class Studio:
    def __init__(self, job: dict):
        self.job, self.fps = job, job.get("fps", 60)
        self.w, self.h = job.get("size", [720, 1280])
        bpy.ops.wm.read_factory_settings(use_empty=True)
        shapes.forget()
        self.sc = bpy.context.scene
        self._engine(job.get("samples", 5))
        self.places, self.roots, self.lamps, self.people, self.things, self.turned = {}, {}, {}, {}, {}, {}
        self.made, self.loose, self.falling = {}, {}, []  # props: one of each kind, the ones in the room, and those still coming down
        self.accent = job.get("accent", "#ff7a5c")
        self.world = set(job.get("world") or [])  # what's true in the whole video: night, christmas
        scenes = job["scenes"]
        self.machines = {}  # number of the scene: the machine on the table
        for i, sc in enumerate(scenes):
            if act.is_machine(sc):
                self._set("workshop")
                self.machines[i] = self._machine(sc["visual"])
                continue
            self._set(sc["visual"].get("setting3d", "office"))
            for shot in sc["visual"].get("shots") or []:
                if "@" in shot:
                    self._set(shot.split("@")[1])
        self.takes = act.make_takes(scenes, job.get("things"), self.world)
        self.shots = act.plan_shots(self.takes, scenes)
        self.perf = {(t.index, m.who): act.Performance(m, t) for t in self.takes for m in t.members}
        for t in self.takes:
            for m in t.members:
                self._person(m.who, t.setting)
        self.now, self.plate = None, None
        self.loud, self.loud_rate = np.array(job.get("loud") or [0.0]), job.get("loud_rate", 100)
        self.tmp = Path(tempfile.mkdtemp(dir="/dev/shm" if os.path.isdir("/dev/shm") else None)) / "f.png"

    # ----- setting up -----
    def _engine(self, samples):
        r, c = self.sc.render, self.sc.cycles
        r.engine, c.device, c.samples, c.seed = "CYCLES", "CPU", samples, 7
        c.use_adaptive_sampling = False
        c.use_denoising, c.denoiser, c.denoising_prefilter, c.denoising_quality = True, "OPENIMAGEDENOISE", "FAST", "BALANCED"
        c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 3, 1, 1, 0
        c.caustics_reflective = c.caustics_refractive = False
        c.use_light_tree, c.sample_clamp_indirect, c.sample_clamp_direct = False, 3, 12
        c.use_fast_gi, c.fast_gi_method, c.ao_bounces_render = True, "REPLACE", 1
        r.use_persistent_data = True
        r.resolution_x, r.resolution_y, r.resolution_percentage = self.w, self.h, 100
        r.image_settings.file_format, r.image_settings.compression = "PNG", 0
        self.sc.view_settings.view_transform, self.sc.view_settings.exposure = "Khronos PBR Neutral", .18
        world = bpy.data.worlds.new("air")
        self.sc.world = world
        world.use_nodes = True
        self.air = world.node_tree.nodes["Background"]
        self.sc.world.light_settings.distance = 1.6
        self.cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
        self.sc.collection.objects.link(self.cam)
        self.sc.camera = self.cam
        self.eye = self._lamp("AREA", (0, -3, 1.6), (0, 0, 1), 1.1, 9, "#fff4e6")  # a soft light by the camera, so eyes and faces read
        self.eye.visible_glossy = False
        self.shine = self._lamp("AREA", (0, 0, 0), None, .3, 0, "#ffffff")  # what a bright screen throws on a face
        self.shine.visible_glossy = False

    def _lamp(self, kind, at, aim, size, power, color):
        d = bpy.data.lights.new("lamp", kind)
        d.energy, d.color = power, shapes.rgb(color)
        if kind == "AREA":
            d.size, d.spread = size, math.radians(150)
        else:
            d.shadow_soft_size = size
        o = bpy.data.objects.new("lamp", d)
        self.sc.collection.objects.link(o)
        o.location, o.visible_camera = at, False
        if aim:
            o.rotation_euler = (Vector(aim) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
        return o

    def _set(self, name):
        if name in self.places:
            return
        root = shapes.empty(f"set-{name}")
        self.places[name] = place = workshop.room(root, self.accent, workshop.WALLS[self.job.get("seed", 0) % len(workshop.WALLS)]) if name == "workshop" else sets.SETS.get(name, sets.office)(root, self.accent)
        bpy.context.view_layer.update()  # or Blender doesn't know yet where the newest things stand
        keep = {id(o) for part, _ in place.parts for o in sets._all(part)}
        body = shapes.empty("fixed", root)
        for c in list(root.children):  # everything that never changes becomes one object
            if c != body and not any(id(o) in keep for o in sets._all(c)):
                m = c.matrix_world.copy()
                c.parent = body
                c.matrix_world = m
        sets.fuse(body)
        self.roots[name] = root
        self.lamps[name] = [(self._lamp(*x), x[4]) for x in place.lights]

    def _machine(self, visual):
        """The same machine in several scenes is built once."""
        key = json.dumps([[{**p, "label": ""} for p in visual.get("parts") or []], visual.get("flows")])
        self.built = getattr(self, "built", {})
        if key not in self.built:
            self.built[key] = workshop.Built(machines.Machine(visual), self.accent)
        return self.built[key]

    def _person(self, who, setting):
        key = (who, setting == "callcenter" and who == "guy")
        if key not in self.people:
            f = cast.Figure(who)
            if key[1]:
                f.headset()
                f.lanyard()
            self.people[key] = f
        return self.people[key]

    def _made(self, name, how):
        """A prop, built once: every duck in a heap is this one again. Returns (its mesh, how wide, how high) for a longest side of 1."""
        if (name, how) not in self.made:
            own = (self.job.get("things") or {}).get(name)
            g = props.make(name, how, own["parts"] if own else None)
            show(g, False)
            self.made[name, how] = (next(o for o in sets._all(g) if o.type == "MESH").data, g["wide"], g["high"])
        return self.made[name, how]

    def _loose(self, p, where):
        """The objects of a prop that stands (or lies in a heap) in a room."""
        if id(p) not in self.loose:
            self.loose[id(p)] = []
            for q in p.spots:
                o = bpy.data.objects.new(p.name, self._made(p.name, p.how)[0])
                self.sc.collection.objects.link(o)
                o.parent, o.scale = self.roots[where], (p.size,) * 3
                self._drop(p, q, o, p.landed + 1)
                self.loose[id(p)].append(o)
        return self.loose[id(p)]

    @staticmethod
    def _drop(p, q, o, t):
        """Put one of them where it is at time t. High up it's out of the picture."""
        o.location, yaw, lean = p.at(q, t)
        o.rotation_euler, o.hide_render = (math.radians(lean), 0, math.radians(yaw)), q[5] - t > .7

    def _around(self, shot, take):
        """The props in the room that this shot looks at."""
        if not shot.place or shot.place == take.setting:
            return take.props
        return next((t.props for t in reversed(self.takes[:take.index]) if t.setting == shot.place), [])

    def _thing(self, f, holds: str):
        """What someone holds: phone, tablet[:dead|glow|text], gift, card, mug, papers, or anything from props.py."""
        name, how, _ = things.thing(holds)
        key = (id(f), holds)
        if key not in self.things and name not in things.HANDS:
            mesh, wide, high = self._made(name, how)
            g, size = shapes.empty("held"), things.IN_HAND.get(name, .30)
            o = bpy.data.objects.new(name, mesh)
            self.sc.collection.objects.link(o)
            o.parent, o.scale, o.location = g, (size,) * 3, (0, 0, 0 if name == "balloon" else -high * size / 2)
            g["wide"], g["high"] = wide * size, high * size
            self.things[key] = g
        if key not in self.things:
            g = shapes.empty("held")
            {"phone": lambda: sets.phone(g), "tablet": lambda: sets.tablet(g, screen=how or "glow"), "gift": lambda: sets.gift(g, (0, 0, -.12), (.26, .22, .22), how if shapes.is_color(how) else SIGN.get(how, "#e8443c")),
             "card": lambda: sets.card(g), "mug": lambda: sets.mug(g, (0, 0, -.042), "#fff1dc", 8), "papers": lambda: setattr(sets.papers(g, (0, 0, 0), 0), "rotation_euler", (math.pi / 2, 0, 0)),
             }.get(name, lambda: sets.phone(g))()
            sets.fuse(g)
            self.things[key] = g
        return self.things[key], name

    def _sign(self, f, words: str):
        txt, _, color = words.partition("|")
        key = (id(f), "sign", words)
        if key not in self.things:
            g = shapes.empty("sign")
            s = sets.sign(txt, SIGN.get(color, SIGN["red"]))
            s.parent, g["wide"], g["top"] = g, s["wide"], s["top"]
            self.things[key] = sets.fuse(g)
        return self.things[key]

    # ----- one moment -----
    def _pose(self, take, t):
        """Put everyone in place for time t (seconds into the video)."""
        if take.index in self.machines:
            self.machines[take.index].pose(t)  # by the video's clock, so nothing jumps at a cut
            pos, target, self.cam.data.lens = self.now.view.camera(t)
            self.cam.location = pos
            self.cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
            self.cam.data.dof.focus_distance = float(np.linalg.norm(pos - target))
            self.eye.location, self.eye.rotation_euler = Vector(pos) * .55 + Vector((0, 0, .5)), self.cam.rotation_euler
            bpy.context.view_layer.update()
            return
        local = t - take.start
        loud = float(np.interp(t * self.loud_rate, np.arange(len(self.loud)), self.loud))
        for m in take.members:
            f = self._person(m.who, take.setting)
            p, face = self.perf[(take.index, m.who)].at(local)
            sx, sz = f.sh.x / .215, f.torso.c / .265
            for k in ("hr", "hl"):
                x, y, z = p[k]
                p[k] = (x * sx, y * (f.torso.b / .15), z * sz)
            x, y, yaw = m.at
            if m.holds and "wide" in self._thing(f, m.holds)[0] and max(p["hr"][1], p["hl"][1]) < -.2:  # hands as far apart as the thing is wide
                near = max(.42, min(1.45, (self._thing(f, m.holds)[0]["wide"] / 2 + .012) / (.15 * sx)))
                for k in ("hr", "hl"):
                    p[k] = (p[k][0] * near, *p[k][1:])
            if m.desk:  # hands rest on the desk, whatever someone's height
                low = (self.places[take.setting].desk + .035) / f.k - (f.legs_h + .04)
                for k in ("hr", "hl"):
                    p[k] = (p[k][0], p[k][1], max(p[k][2], low) if p[k][1] < -.16 else p[k][2])
            what = things.thing(m.holds)[0] if m.holds else ""
            p.update(x=x, y=y, z=.0, yaw=yaw, free="rl" if not what else "" if what not in things.ONE_HAND else "r" if what == "phone" else "l")
            f.pose(p)
            talk, shape = act.mouth(take.words, local, loud) if m.speaks and loud > .05 else (0.0, 0.0)
            f.face.set(face, talk=talk, shape=shape, blink=face["blink"], t=t)
            f.face.drip(face["drip"], local)
            if m.holds:
                g, name = self._thing(f, m.holds)
                if name == "mug":  # a big one, between both hands
                    g.parent, g.scale = f.chest, (2.2, 2.2, 2.2)
                    g.location, g.rotation_euler = (Vector(p["hr"]) + Vector(p["hl"])) / 2 + Vector((0, -.03, .03)), (math.radians(6), 0, 0)
                elif name == "balloon":  # by its string, beside the head
                    g.parent, g.location, g.rotation_euler = f.chest, Vector(p["hr"]) + Vector((0, -.03, .01)), (0, math.radians(-19 + 2 * math.sin(t * 1.9)), 0)
                elif name in things.ONE_HAND:
                    g.parent = f.arm["l" if name == "phone" else "r"][3]
                    g.location, g.rotation_euler = (0, .040, .075 if name == "phone" else .098), (0, 0, math.pi)  # its front looks away from the palm
                else:
                    g.parent = f.chest
                    mid = (Vector(p["hr"]) + Vector(p["hl"])) / 2
                    if name not in things.HANDS:  # tall things hang lower, so they never cover the face
                        mid.z = min(mid.z - .025, .53 - .085 - g["high"] / 2)
                    g.location, g.rotation_euler = mid + Vector((0, -.045, .085)), (math.radians(-38 if name == "tablet" and "show" not in m.action and not m.speaks else -6), 0, 0)
                    if name == "tablet" and "dead" not in m.holds:
                        head = f.head.matrix_world.translation
                        self.shine.location = Vector((head.x, head.y, 0)) + Vector((0, -.62, self._head(f) - .42))
                        self.shine.rotation_euler = (Vector((head.x, head.y, self._head(f))) - self.shine.location).to_track_quat("-Z", "Y").to_euler()
            if m.sign:
                g = self._sign(f, m.sign)
                g.parent = f.root
                pop = min(1.0, max(.001, local / .16)) if take.index == 0 or self._last_sign(take.index, m.who) != m.sign else 1.0
                s = pop * (1 + .35 * math.sin(math.pi * min(1, pop)) * (pop < 1)) / f.k
                beside = [abs(x.at[0] - m.at[0]) for x in take.members if x.sign and x.who != m.who]
                s *= min(1.0, *((q - .04) / g["wide"] for q in beside)) if beside else 1  # two signs never run into each other
                g.location = (0, -.05, self._top(f) + .20 + .012 * math.sin(t * 2.4))
                g.scale = (s, s, s)
                lean, yaw = self.turned.get(id(g), (0, .2 * f.root.rotation_euler.z))
                g.rotation_euler = (lean, math.radians(2.0 * math.sin(t * 1.7)), yaw - f.root.rotation_euler.z)
        for p, objs in self.falling:
            for q, o in zip(p.spots, objs):
                self._drop(p, q, o, t)
        bpy.context.view_layer.update()

    def _last_sign(self, i, who):
        return next((m.sign for t in reversed(self.takes[:i]) for m in t.members if m.who == who), "")

    @staticmethod
    def _head(f):
        return (f.legs_h + .04 + 2 * f.torso.c - .012 + f.skull.c - .012) * f.k

    def _top(self, f):
        return f.legs_h + .04 + 2 * f.torso.c + 2 * f.skull.c + {"mom": .10, "bot": .16, "kid": .08, "boss": .0}.get(f.kind, .05)

    @staticmethod
    def _other(m, take):
        return next(x for x in take.members if x.who != m.who)

    def _aim(self, shot, take):
        """Camera position, what it looks at, lens."""
        place, by = self.places[shot.place or take.setting], {m.who: m for m in take.members}
        kind = shot.kind
        held = None if shot.place else next((m for m in take.members if things.thing(m.holds)[0] == shot.on), None)
        lies = next((p for p in self._around(shot, take) if p.name == shot.on), None)
        if kind == "insert" and (held or lies or shot.on in place.marks):
            az, el = 8, 8
            if held:
                g, name = self._thing(self._person(held.who, take.setting), held.holds)
                target, wide = g.matrix_world.translation.copy(), .80 if shot.titled else .44 if name in things.ONE_HAND else .58
                if "wide" in g:
                    wide = max(wide, 1.75 * g["wide"] * g.matrix_world.to_scale().x, 1.3 * g["high"] * g.matrix_world.to_scale().x)
                    if held.holds.startswith("balloon"):
                        target.z += .5 * g["high"]
            elif lies and len(lies.spots) > 1:  # a heap: so many that they don't fit in the picture
                top, xs = max(q[2] for q in lies.spots) + .8 * lies.size, sorted(q[0] for q in lies.spots)
                target, el = Vector((sum(xs) / len(xs), sorted(q[1] for q in lies.spots)[len(xs) // 2], min(q[2] for q in lies.spots) * .45 + top * .55)), 13
                wide = max(.62, min(1.15, .74 * (xs[-1] - xs[0] + lies.size)))
            elif lies:
                (x, y, z, *_), (_, w, h) = lies.spots[0], self._made(lies.name, lies.how)
                target, wide = Vector((x, y, z + h * lies.size / 2)), max(.55, 1.75 * w * lies.size, 1.15 * h * lies.size)
            else:
                p = place.marks[shot.on]
                target, wide = Vector((p[0], p[1], p[2] if len(p) == 4 else .8)), p[3] if len(p) == 4 else 1.3
        else:
            m = by.get(shot.on) or (take.members[0] if take.members else None)
            if m is None:
                return Vector((0, -4, 1.3)), Vector((0, 0, 1.1)), 40
            f = self._person(m.who, take.setting)
            hz = self._head(f)
            target = Vector((m.at[0], m.at[1], hz))
            wide = {"closeup": .74, "medium": 1.0, "low": 1.15, "wide": 2.0, "over": 1.20}.get(kind, 1.2)
            side = 0 if m.look is None else (1 if m.look > 0 else -1)
            az = {"closeup": 13, "medium": 9, "low": 10}.get(kind, 0) * (side or (1 if (take.index + (kind == "closeup")) % 2 else -1))
            el = {"low": -13, "wide": 7, "two": 4, "medium": 3, "closeup": 2}.get(kind, 4)
            if kind in ("two", "wide") and len(take.members) > 1:
                xs = [x.at[0] for x in take.members]
                heads = [self._head(self._person(x.who, take.setting)) for x in take.members]
                target = Vector(((min(xs) + max(xs)) / 2, min(x.at[1] for x in take.members), max(heads) * .7 + min(heads) * .3))
                wide = max(wide if kind == "wide" else 1.3, max(xs) - min(xs) + (.86 if kind == "wide" else .72))
                az = 0
            if kind == "over" and len(take.members) > 1:  # from the other one's side: they're big, soft and from the side, we look at this face
                o = self._other(m, take)
                dx, dy, side = o.at[0] - m.at[0], o.at[1] - m.at[1], 1 if o.at[0] > m.at[0] else -1
                apart = lambda a: side * dx * math.cos(math.radians(a)) + dy * math.sin(math.radians(a))
                az = side * next((a for a in range(46, 2, -4) if apart(a) > .62), 0)  # never so far that one head covers the other
                target = Vector(((m.at[0] + o.at[0]) / 2, (m.at[1] + o.at[1]) / 2, hz * .7 + self._head(self._person(o.who, take.setting)) * .3))
                wide = apart(abs(az)) + .72
        high = wide * self.h / self.w
        line = .57 if shot.titled and kind == "insert" else FACE_LINE.get(kind, .4)
        signed = [] if kind == "insert" else [x for x in (take.members if kind in ("two", "wide") else [m]) if x.sign]
        if signed:  # the whole sign is in the picture, under the title if there is one
            made = [(self._person(x.who, take.setting), self._sign(self._person(x.who, take.setting), x.sign), x.at[0]) for x in signed]
            reach = max((self._top(q) + .20) * q.k + g["top"] for q, g, _ in made) - target.z
            room, most = (.24, .54) if shot.titled else (.07, .49)
            high = max(high, reach / (most - room), 2 * max(abs(x - target.x) + g["wide"] / 2 + .07 for _, g, x in made) * self.h / self.w)
            line = max(line, reach / high + room)
        if kind in ("two", "wide") and things.at_their_feet(take.props):  # a little more floor
            line -= .055
        target = target - Vector((0, 0, (.5 - line) * high))
        lens = LENS.get(kind, 50)
        dist = high / 2 * lens / 18
        a, e = math.radians(az), math.radians(el)
        pos = target + dist * Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        pos.z = max(.25, min(2.45, pos.z))
        return pos, target, lens

    def _start_machine(self, shot):
        """Nothing but the machine on its table. The camera goes around it, so every picture is drawn whole."""
        built, self.now, self.plate, self.moving = self.machines[shot.scene], shot, None, []
        for n, root in self.roots.items():
            show(root, n == "workshop")
            for lamp, power in self.lamps[n]:
                lamp.hide_render, lamp.data.energy = n != "workshop", power
        for f in self.people.values():
            show(f.root, False)
        for g in [*self.things.values(), *[b.root for b in self.built.values()]]:
            show(g, g is built.root)
        self.roots["workshop"].location.z = built.m.floor - .10
        air = self.places["workshop"].air
        self.air.inputs[0].default_value, self.air.inputs[1].default_value = (*shapes.rgb(air[0]), 1), air[1]
        self.shine.hide_render, self.eye.data.energy = True, 60  # looks into the housings
        self.cam.data.dof.use_dof, self.cam.data.dof.aperture_fstop = True, 5.6

    def start_shot(self, shot):
        if shot.view:
            return self._start_machine(shot)
        for b in getattr(self, "built", {}).values():
            show(b.root, False)
        take, where = self.takes[shot.scene], shot.place or self.takes[shot.scene].setting
        around = self._around(shot, take)
        people = [] if shot.place or (shot.kind == "insert" and any(p.name == shot.on for p in around) and not any(things.thing(m.holds)[0] == shot.on for m in take.members)) else list(take.members)
        state = self.world | {q.split("@")[0] for q in take.state if q.endswith("@" + where) or ("@" not in q and where == take.setting)}
        if shot.lit:
            state -= {"lights off"}
        if shot.kind in ("two", "wide", "over"):
            state |= {"crowd"}
        off = "lights off" in state or (self.places[where].outdoors and bool(state & {"night", "christmas"}))
        for n, root in self.roots.items():
            show(root, n == where)
            for lamp, power in self.lamps[n]:
                lamp.hide_render = n != where or (lamp.data.type == "POINT" and off != self.places[n].outdoors)  # lamps: out in the dark indoors, on at night in the street
                lamp.data.energy = power * ((.82 if people else .34) if off else 1)  # faces stay bright, even in the dark
        place = self.places[where]
        for part, rule in place.parts:
            show(part, rule(state))
        lying = [(p, self._loose(p, where)) for p in around]
        here = {id(o) for _, objs in lying for o in objs}
        for objs in self.loose.values():
            for o in objs:
                o.hide_render = id(o) not in here
        self.falling = [(p, objs) for p, objs in lying if p.landed + .3 > shot.start]
        for p, objs in lying:
            for q, o in zip(p.spots, objs):
                self._drop(p, q, o, max(shot.start, 0) if p.landed else 1)
        self.air.inputs[0].default_value = (*shapes.rgb("#aebfff" if off else place.air[0]), 1)
        self.air.inputs[1].default_value = place.air[1] * ((.80 if people else .42) if off else 1)
        self.eye.data.energy = 9 * (.45 if off and not people else 1)
        raised = shot.kind == "insert" and any(things.thing(m.holds)[0] == shot.on for m in take.members)
        self._pose(take, (shot.start + shot.end) / 2 if raised else shot.start)  # look at where they're holding it up, not at the hand on its way
        pos, target, lens = self._aim(shot, take)
        self.cam.location, self.cam.data.lens = pos, lens
        self.cam.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
        for m in take.members:  # signs turn to the camera
            if m.sign:
                g = self._sign(self._person(m.who, take.setting), m.sign)
                to = pos - g.matrix_world.translation
                self.turned[id(g)] = .8 * math.atan2(-to.z, math.hypot(to.x, to.y)), .85 * math.atan2(to.x, -to.y)
        if raised or any(m.sign for m in take.members):
            self._pose(take, shot.start)
        if shot.kind in ("closeup", "medium", "low", "insert"):  # nobody else's half face at the edge of the picture
            bpy.context.view_layer.update()
            people = [m for m in people if shot.on in (m.who, things.thing(m.holds)[0]) or self._seen(self._person(m.who, take.setting)) > .8]
        elif shot.kind == "over" and len(people) > 2:
            on = next((m for m in people if m.who == shot.on), people[0])
            people = [on, self._other(on, take)]
        here = {id(self._person(m.who, take.setting)) for m in people}
        used = set()
        for m in people:
            f = self._person(m.who, take.setting)
            if m.holds:
                used.add(id(self._thing(f, m.holds)[0]))
            if m.sign and shot.kind != "insert" and (shot.kind != "over" or m.who == shot.on):
                used.add(id(self._sign(f, m.sign)))
        for f in self.people.values():
            show(f.root, id(f) in here)
        for g in self.things.values():
            show(g, id(g) in used)
        bright = next((m.holds for m in people if m.holds.startswith("tablet") and "dead" not in m.holds), "")
        self.shine.hide_render = not bright
        self.shine.data.energy, self.shine.data.color = .55 * (1.7 if off else 1), shapes.rgb("#c4ffdf" if "%" in bright else "#cfe8ff")
        d = self.cam.data.dof
        d.use_dof, d.aperture_fstop = True, STOP.get(shot.kind, 4)
        on = next((m for m in take.members if m.who == shot.on), None)
        focus = Vector((on.at[0], on.at[1] - .2, target.z)) if on else target
        d.focus_distance = (focus - pos).length
        self.eye.location = pos + Vector((.25, .3, .45))
        self.eye.rotation_euler = (target - self.eye.location).to_track_quat("-Z", "Y").to_euler()
        self.now = shot
        self.moving = [o for m in people for o in sets._all(self._person(m.who, take.setting).root) if o.type == "MESH" and not o.hide_render]
        for m in people:
            if m.holds:
                self.moving += [o for o in sets._all(self._thing(self._person(m.who, take.setting), m.holds)[0]) if o.type == "MESH"]
        self.moving = list({id(o): o for o in self.moving}.values())
        for _, objs in self.falling:  # still in the air: not even their shadows belong in the empty set
            self.moving += objs
            for o in objs:
                o.hide_render = True
        self._pose(take, (shot.start + shot.end) / 2)  # shadows as they are for most of the shot: at its start people may still be on their way in
        for o in self.moving:  # the empty set, with the characters' shadows but not the characters
            o.visible_camera = False
        self.plate = self._render(None)
        for o in self.moving:
            o.visible_camera = True

    def _screen(self, objs):
        """Where the corners of these objects are in the picture, in pixels."""
        pts = np.array([[*(o.matrix_world @ Vector(c)), 1] for o in objs for c in o.bound_box]).T
        dg = bpy.context.evaluated_depsgraph_get()
        q = np.array(self.cam.calc_matrix_camera(dg, x=self.w, y=self.h)) @ np.array(self.cam.matrix_world.inverted()) @ pts
        q = q[:, q[3] > .05]
        return (q[0] / q[3] + 1) / 2 * self.w, (1 - q[1] / q[3]) / 2 * self.h

    def _seen(self, f) -> float:
        """How much of someone's head is in the picture, from side to side (0-1)."""
        x, _ = self._screen([o for o in f.head.children if o.name.startswith("skull")])
        return max(0.0, min(self.w, x.max()) - max(0, x.min())) / max(1.0, x.max() - x.min()) if len(x) else 0.0

    def _box(self):
        """The part of the picture the characters are in, in pixels, with some room for their shadows."""
        bpy.context.view_layer.update()
        seen = [o for o in self.moving if not o.hide_render]
        if not seen:
            return None
        x, y = self._screen(seen)
        pad = .045 * self.w
        x0, x1 = max(0, x.min() - pad), min(self.w, x.max() + pad)
        y0, y1 = max(0, y.min() - pad), min(self.h, y.max() + pad)
        x0, x1, y0, y1 = int(x0) // 8 * 8, min(self.w, (int(x1) // 8 + 1) * 8), int(y0) // 8 * 8, min(self.h, (int(y1) // 8 + 1) * 8)
        return (x0, y0, x1, y1) if x1 - x0 > 16 and y1 - y0 > 16 else None

    def _render(self, box):
        r = self.sc.render
        r.use_border = r.use_crop_to_border = bool(box)
        if box:
            x0, y0, x1, y1 = box
            r.border_min_x, r.border_max_x = x0 / self.w, x1 / self.w
            r.border_min_y, r.border_max_y = 1 - y1 / self.h, 1 - y0 / self.h
        r.filepath = str(self.tmp)
        with quiet():
            bpy.ops.render.render(write_still=True)
        return cv2.imread(str(self.tmp))

    def shot_at(self, t: float):
        return next((s for s in self.shots if s.start <= t + 1e-6 < s.end), self.shots[-1])

    def drawn(self, t: float) -> np.ndarray:
        """The scene at t seconds, before the finish and the camera's own moves."""
        shot = self.shot_at(t)
        if shot is not self.now:
            self.start_shot(shot)
        self._pose(self.takes[shot.scene], t)
        return self._render(None) if shot.view else self._lay(self.plate.copy(), self._box())

    def _lay(self, img, box):
        """Draw this part of the picture and lay it in."""
        if box:
            x0, y0, x1, y1 = box
            part = self._render(box)[: y1 - y0, : x1 - x0]
            ph, pw = part.shape[:2]
            img[y0:y0 + ph, x0:x0 + pw] = _blend(img[y0:y0 + ph, x0:x0 + pw], part, (x0 > 0, y0 > 0, x0 + pw < self.w, y0 + ph < self.h))
        return img

    def picture(self, t: float) -> np.ndarray:
        """The finished picture at t seconds, 1080x1920."""
        img = self.drawn(t)
        return self._finish(_grade(img), self.now, t)

    def film(self, lo: int, hi: int):
        """Finished pictures number lo to hi. Every second one is worked out from its two neighbours; what moves too fast
        for that is drawn for real."""
        kept = {}

        def drawn(i):
            if i not in kept:
                for old in [k for k in kept if k < i - 2]:
                    del kept[old]
                kept[i] = self.drawn(i / self.fps)
            return kept[i]

        for i in range(lo, hi):
            t = i / self.fps
            shot = self.shot_at(t)
            odd = i % 2 and self.fps > 30
            if odd and self.shot_at((i - 1) / self.fps) is shot is self.shot_at((i + 1) / self.fps):
                img, lost = _between(drawn(i - 1), drawn(i + 1))
                if lost:
                    self._pose(self.takes[shot.scene], t)
                for box in lost:
                    self._lay(img, box)
            else:
                img = drawn(i)
            yield self._finish(_grade(img), shot, t)

    def record(self, lo: int, hi: int, path: Path):
        W, H = self.job.get("out", [1080, 1920])
        tmp = path.with_suffix(".tmp.mp4")
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264",
                               "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(self.fps), "-g", str(self.fps), str(tmp)], stdin=subprocess.PIPE)
        t0 = time.time()
        for n, img in enumerate(self.film(lo, hi), 1):
            ff.stdin.write(img.tobytes())
            if n % 60 == 0 or n == hi - lo:
                print(f"{path.stem}: {n}/{hi - lo} frames, {(time.time() - t0) / n:.2f}s each", flush=True)
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
        tmp.rename(path)

    def _finish(self, img, shot, t):
        """The camera's own moves: slow zoom, shake, whip."""
        q, d = t - shot.start, shot.end - shot.start
        z = shot.zoom[0] + (shot.zoom[1] - shot.zoom[0]) * (q / max(.1, d))
        dx = dy = rot = 0.0
        if shot.shake:
            k = shot.shake * math.exp(-q * 3.4)
            dx, dy, rot = 13 * k * math.sin(q * 57), 11 * k * math.sin(q * 71 + 1), .55 * k * math.sin(q * 43)
            z += .03 * k
        for at, hard in shot.bumps:
            if 0 <= t - at < .8:
                k = hard * math.exp(-(t - at) * 7)
                dx, dy, z = dx + 5 * k * math.sin((t - at) * 61), dy + 17 * k * math.cos((t - at) * 48), z + .02 * k
        whip = 0
        if shot.whip and q < .2:
            whip = (1 - q / .2) ** 3
            dx += 0 if shot.view else 420 * whip  # around a machine the camera itself swings
        W, H = self.job.get("out", [1080, 1920])
        s = W / self.w * z
        m = cv2.getRotationMatrix2D((self.w / 2, self.h * .43), rot, s)
        m[0, 2] += W / 2 - self.w / 2 + dx
        m[1, 2] += H * .43 - self.h * .43 + dy
        out = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        return cv2.blur(out, (1 + int(110 * whip), 1)) if whip > .02 else out


_flow = None


def _between(a, b):
    """The picture halfway between two neighbours: every point moves half of its way. Also says which parts got lost
    [(x0, y0, x1, y1)]: where going forward from a and back from b don't end up with the same picture."""
    global _flow
    if _flow is None:
        _flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    h, w = a.shape[:2]
    if np.array_equal(a, b):
        return a.copy(), []
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    ab, ba = _flow.calc(ga, gb, None), _flow.calc(gb, ga, None)
    fa = cv2.remap(a, x - ab[..., 0] / 2, y - ab[..., 1] / 2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb = cv2.remap(b, x - ba[..., 0] / 2, y - ba[..., 1] / 2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    off = cv2.morphologyEx((np.abs(fa.astype(np.int16) - fb).max(2) > 26).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, name, st, _ = cv2.connectedComponentsWithStats(off)
    off = np.isin(name, 1 + np.flatnonzero(st[1:, 4] > 30)).astype(np.uint8)  # a few pixels: nobody sees that
    pad, grid = 28, 8
    _, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(off, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)))
    lost = [(x // grid * grid, y // grid * grid, min(w, -(-(x + bw) // grid) * grid), min(h, -(-(y + bh) // grid) * grid)) for x, y, bw, bh, _ in st[1:].tolist()]
    return cv2.addWeighted(fa, .5, fb, .5, 0), lost


def _blend(old, new, soft, edge=22):
    """Lay the new part over the old picture with soft edges, so no border shows."""
    h, w = new.shape[:2]
    a = np.ones((h, w), np.float32)
    ramp = np.linspace(0, 1, edge, dtype=np.float32)
    if w > 2 * edge and h > 2 * edge:
        if soft[0]:
            a[:, :edge] *= ramp
        if soft[2]:
            a[:, -edge:] *= ramp[::-1]
        if soft[1]:
            a[:edge] *= ramp[:, None]
        if soft[3]:
            a[-edge:] *= ramp[::-1][:, None]
    a = a[..., None]
    return (new * a + old * (1 - a) + .5).astype(np.uint8)


_vig = {}


def _grade(img):
    """Film-like finish: a glow around bright lights, a bit more contrast, softly darker corners."""
    h, w = img.shape[:2]
    if (h, w) not in _vig:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r = ((x / w - .5) / .75) ** 2 + ((y / h - .47) / .72) ** 2
        _vig[(h, w)] = (1 - .24 * np.clip(r, 0, 1) ** 1.3)[..., None]
    f = img.astype(np.float32) / 255
    s = cv2.resize(f, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    glow = cv2.GaussianBlur(np.clip(s - .82, 0, 1), (0, 0), 9) * 1.5 + cv2.GaussianBlur(np.clip(s - .82, 0, 1), (0, 0), 28) * .8
    f = f + cv2.resize(glow, (w, h)) * (1 - f)
    f = np.clip(f, 0, 1)
    f = f * .78 + (f * f * (3 - 2 * f)) * .22
    g = f.mean(2, keepdims=True)
    f = (g + (f - g) * 1.06) * _vig[(h, w)]
    return (np.clip(f, 0, 1) * 255 + .5).astype(np.uint8)


class quiet:
    """Blender prints a line for every picture; send that nowhere."""

    def __enter__(self):
        sys.stdout.flush()
        self.old, self.null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1)

    def __exit__(self, *a):
        os.dup2(self.old, 1)
        os.close(self.old)
        os.close(self.null)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    ap.add_argument("--part", default="1/1")
    ap.add_argument("--stills", default="")
    ap.add_argument("--draft", action="store_true", help="small, quick and rough, to check the acting")
    a = ap.parse_args()
    job = json.loads(Path(a.job).read_text())
    if a.draft:
        job.update(size=[360, 640], out=[540, 960], samples=5, fps=20)
    t0 = time.time()
    st = Studio(job)
    print(f"built in {time.time() - t0:.1f}s, {len(st.shots)} shots", flush=True)
    if a.stills:
        times = [(s.start + s.end * 1.0) / 2 for s in st.shots] if a.stills == "shots" else [float(x) for x in a.stills.split(",")]
        k, n = (int(x) for x in a.part.split("/"))
        for i, t in list(enumerate(times))[k - 1::n]:
            cv2.imwrite(str(Path(a.out).with_name(f"{Path(a.out).stem}-{i + 1:02d}.jpg")), st.picture(t), [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"still {i + 1} at {t:.2f}s", flush=True)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k, n = (int(x) for x in a.part.split("/"))
    for lo, hi in act.stretches(job["scenes"], st.fps, k, n):
        st.record(lo, hi, out / f"{lo:05d}.mp4")


if __name__ == "__main__":
    main()
