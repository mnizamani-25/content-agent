"""3D scenes, drawn with three.js (MIT, assets/js/three.min.js) in the same headless Chromium. Still free.

Two layouts:
- skit3d: cartoon 3D characters (guy, boss, bot, customer) acting in a set (office, call center, home,
  stage), with moods, lip sync on the speaker's words and camera moves. For comedy skits.
- cutaway: a machine that's cut open, built from simple parts, with glowing energy flowing through it along
  paths and labels popping in. For "how it works" videos (engines, turbines, appliances).

The real pictures come from our studio in Blender (studio/). What's drawn here is the simple version for a
computer that doesn't have Blender.

Everything is a function of the scene time t (window.tick), so frames are exact and repeatable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Character = Literal["guy", "boss", "bot", "customer", "mom", "kid"]
Set3D = Literal["office", "callcenter", "home", "kitchen", "stage", "street", "store"]
Camera = Literal["push_in", "orbit", "whip", "shake", "low_angle", "closeup"]


class Part(BaseModel):
    shape: Literal["box", "cylinder", "sphere", "cone", "torus", "gear", "fan", "coil", "pipe"]
    # box [width, height, depth]; cylinder [radius, height]; sphere [radius]; cone [radius, height];
    # torus [ring radius, tube radius]; gear [radius, thickness, teeth]; fan [radius, depth, blades];
    # coil (a spring or a winding) [radius, height, turns]; pipe [radius], along `points`.
    # Keep the whole machine within about -3..3 on each axis.
    size: list[float] = Field(default_factory=lambda: [1, 1, 1])
    points: list[list[float]] = Field(default_factory=list)  # pipe only: 2+ [x, y, z] points it goes through (added to pos)
    pos: list[float] = Field(default_factory=lambda: [0, 0, 0])
    rot: list[float] = Field(default_factory=lambda: [0, 0, 0])  # degrees around x, y, z
    color: str = "#8fb7ff"
    solid: bool = False  # false = a housing, cut open at the front so you see what's inside; true = a solid part
    label: str = ""  # max 3 words; pops in with a line to the part
    spin: float = 0  # turns per second around the part's own axis (gears, fans, turbines, crankshafts)
    move: list[float] = Field(default_factory=list)  # [dx, dy, dz]: slides back and forth (pistons, valves)
    speed: float = 1.5  # back-and-forth cycles per second for `move`


class Flow(BaseModel):
    points: list[list[float]]  # 3+ [x, y, z] points the energy travels through, in order; only ONE point = a flash there (a spark, an explosion)
    color: str = "#ffb020"  # e.g. fuel/heat orange, electricity cyan, air white-blue, water blue
    label: str = ""
    speed: float = 0.5  # trips along the path per second; flashes per second
    size: float = 0.3  # only for a flash: how far it reaches


class Thing(BaseModel):
    """Something for a skit that our prop box doesn't have, built from simple parts like a machine."""
    name: str  # one or two words, how the scenes call it: "robot_butler"
    parts: list[Part]  # 3-15 parts; it faces the front (+z)
    size: float = 0.5  # how long its longest side is in the room, in metres (people are 1.4 tall)


def _props() -> str:
    from .studio.things import PROPS

    names = list(PROPS)
    return ",\n  ".join(", ".join(names[i:i + 14]) for i in range(0, len(names), 14))


def _poses() -> str:
    from .studio.act import POSES

    names = [*POSES, "nod", "shake"]
    return ",\n  ".join(", ".join(names[i:i + 11]) for i in range(0, len(names), 11))


GUIDE = """3D layouts (filmed for free in our own little studio):
- skit3d: characters acting out a moment, filmed like a sitcom: furnished rooms, soft light, a camera that cuts every 1-3
  seconds by itself, lips that match the words, and the small sounds (cloth, keys, a handset, the room) added for you.
  ONE SCENE = ONE LINE, or one silent look. A 20-second skit has 8-10 scenes, a 30-second one 11-13.
  On the scene itself:
  `speaker`: who says the line. `how`: how to say it, in a few words ("deadpan, bored", "shrieking, voice cracking",
  "whispering, sure someone's listening"). The voices are actors, so ALWAYS write one, and make neighbours contrast: the
  loud caller, the dry help desk guy. `pause`: silence after the line (0.2-0.8), only where the joke needs a beat.
  `seconds`: how long a scene without narration lasts, for a silent reaction (0.8-1.6). One of those right after the
  punchline is worth more than another line. Something that happens is heard: two or three times per skit, put a sound in
  brackets right before its word: "Sir. [crickets] That's a mug.", "[buzzer] Nope. Everybody uses that one." [buzzer] = wrong,
  [ding] = right, [crickets] = awkward, [record_scratch] = a twist, [drumroll] = a reveal, [cash] = money, [tada] = a win,
  and [phone], [door], [typing], [boom], [bonk], [boing], [squeak], [rewind], [power_up], [alarm], [crow].
  In the `visual`:
  `setting3d`: callcenter (desk, headsets, coworkers), home (living room), kitchen (fridge, stove, sink, table), office,
  street (shops, cars), store (supermarket), stage (theatre). For a phone call, cut between the two
  sides: the guy in callcenter, the caller at home.
  `cast`: 1-3 of guy (help desk, curly brown hair, round glasses, blue polo), customer (curly orange hair, purple hoodie),
  boss (bald, white moustache, suit, red tie), bot (the channel's little robot), from left to right, in the same order
  every time. FAMILY SERIES ONLY: mom (bun, pink sweater) and kid (about 8, spiky hair), at home or in the kitchen, never with the others.
  `moods`: one per cast member, and they may change every scene: happy, shocked, angry, panicking, crying, sleeping,
  thinking, smug, laughing, sweating, deadpan, confused, sad, neutral. People laugh at the face of the one who LISTENS.
  `actions`: one per cast member, what the hands do; "" = we pick something that fits the mood; "a+b" = first a, then b:
  {poses}.
  `holds`: one per cast member: phone, tablet, gift, card, mug, papers, or any prop (below). "tablet:dead" has an empty battery
  on its screen, "tablet:glow" is charging, "tablet:4%" shows that text. With the action "show" we get a close look at it. A big
  mug held in both hands is a great way to end smug. Everything but a phone or a card takes both hands: no waving with it.
  Nothing vanishes out of a hand: keep it in `holds` for as long as it matters, and let its text change ("tablet:SLIDE 2").
  `props`: things in the room. SHOW WHAT THE JOKE IS ABOUT: nobody should have to imagine the forty ducks. "duck" = one,
  "duck*40" = a heap of forty. They stay there until a later scene in the same room lists others (["none"] = all gone). List them
  on the first scene and they're simply there; list them on a later scene and each one falls in from above, with a bump, exactly
  on the word that names it, and everybody looks. So a list is a gag: "Plus dishes, laundry, and the dog" with props ["dishes",
  "laundry", "dog"] and the shot "two kid" drops three things at the kid's feet, one per word. One more thing that lands in the
  silent last scene (a "washer": big ones shake the picture) is a strong ending, but two videos in a row shouldn't end the same
  way. For a single new thing we cut to it on its word, or say so yourself: "insert duck". At most five things in a room. We have:
  {props}.
  After a colon: a colour ("balloon:#59b4ff"), or what's written on it (box, board, laptop, letter, receipt, trophy, book, cake,
  chip, battery, coffee, money, coin, balloon, fridge, washer: "board:WILL PROMPT FOR FOOD", "laptop:ERROR"). "chart:down" goes down.
  Something else? Describe it in the script's `things` (name, parts as for a machine below, all `solid`, and its size in metres)
  and use its name in `holds` or `props`.
  `signs`: one per cast member, a tag floating above the head, 1-3 words as "text|colour": "4%|red", "$12|green". For an
  "In this world..." skit: keep it there in every scene and let the number change. Also good for what someone picks, scores or owes.
  `state`: what just changed in the room: "lights off", "plugged" (home at Christmas: a tablet hangs on the tree lights),
  "fridge open" (kitchen: full of food) or "fridge empty" (kitchen: open, with nothing in it but the light). Cut to it: "insert fridge".
  What's true in the whole video goes in the script's `world`: night, christmas.
  `headline`: only on the FIRST scene: the title, which says who and what ("He called *tech support* on Christmas").
  `card`: a jump in time, on the first scene after it: "5 minutes later".
  `shots`: leave it empty and we pick the camera. Or 1-3 per scene, in order: "two" (everyone), "medium guy",
  "closeup customer", "wide", "low boss" (from below, powerful), "over guy" (both of them from the side, looking at guy's face), "insert tablet" (a close look at a thing they
  hold or that's in the room), "insert tree@home" (something in another room). The kitchen
  always has "insert fridge", "insert stove", "insert sink" and "insert table" (dinner is on it). The best use: cut to the listener's face halfway a line.
  `camera`: shake (a big moment) or whip (a fast swing into the scene), at most twice per video. Otherwise leave it.
- cutaway: a real-looking model of a machine, cut open, on a table in a photo studio. The camera drifts around it, moves in on
  the part you're talking about, and shows a part's label on the word that names it. ONE SCENE = ONE SENTENCE about ONE thing
  (2-4 seconds). examples/car_engine.json is a complete one: read it for how a machine is built, then build yours from scratch.
  Describe the machine ONCE, in the script's `machine`: a list of 8-25 parts (more real parts look better than a few big ones).
  The scenes leave `parts` empty. x = right, y = up, z = towards us; fit it inside -3..3: we scale it to fill the picture.
  box [width, height, depth], sphere [radius], and upright ones: cylinder [radius, height], cone [radius, height], coil [radius,
  height, turns] (a spring or a winding); rot [0, 0, 90] lays those down, [90, 0, 0] points them at us. Facing us already:
  gear [radius, thickness, teeth], fan [radius, depth, blades], torus [ring radius, tube radius]. pipe [radius] runs smoothly
  through its `points`, and so does what flows in it.
  `solid`: false for anything you look INTO (housing, tank, cylinder, pipe): its front half is cut away, so everything inside
  shows. true for what's inside or outside it (piston, rotor, valve, screw, handle). Never put something behind a solid part.
  `color`: greys look like metal, colours like plastic. Give parts that do different jobs clearly different colours, and use
  the flow's colour family for its pipe (blue = cold, red or orange = hot, yellow = electricity).
  `move` [dx, dy, dz] slides back and forth `speed` times a second (piston: [0, 0.5, 0]), `spin` = turns per second (0.3-1.5).
  Things that work together move together: a piston and its rod get the same `move` and `speed`.
  `label`: the part's name, at most 3 words. It only shows in the scenes whose narration says that name, so use the same words,
  and name one or two parts per scene. The camera goes by it too: the first and the last scene show the whole machine, the others
  go in on the part they name (and cut to a second one on its word). A scene that names no part shows the whole thing again.
  In each scene's `visual`: `flows`, 1-3 of them with 3-6 points each: through the open housings and pipes, never through a
  solid part. `speed` 0.3-0.6. A flow's `label` shows in the scene it's in. A flow with only ONE point is a flash of light: a
  spark (`size` 0.3) or an explosion (`size` 0.8). It goes off when parts with the same `speed` reach the far end of their
  `move`. Show what the words say: when something sparks, burns, heats or lights up, there's a flash.
  `headline` only on the first scene ("How a fridge *actually works*"). `camera`: push_in, orbit (the first scene), low_angle
  (big and powerful), closeup (starts on the detail), whip or shake at most once.
  Topics: car engine, jet engine, electric motor, fridge, AC unit, solar panel, battery, toilet flush, coffee machine. Never
  weapons or weapon parts.""".replace("{poses}", _poses()).replace("{props}", _props())


_LIB = None


def _three() -> str:
    global _LIB
    if _LIB is None:
        _LIB = (Path(__file__).resolve().parent.parent / "assets" / "js" / "three.min.js").read_text()
    return _LIB


CSS3D = """
#gl{position:absolute;inset:0;width:1080px;height:1920px}
.l3d .headline{color:#fff;-webkit-text-stroke:10px rgba(15,12,25,.85);paint-order:stroke fill;text-shadow:0 8px 0 rgba(0,0,0,.35)}
.l3d .headline .hl{color:var(--accent3d,var(--accent))}
.l3d .top{top:170px}
.lab3d{position:absolute;transform:translate(-50%,-50%) scale(0);transform-origin:center;padding:10px 22px;border-radius:18px;
  background:rgba(8,18,38,.82);border:3px solid #6fd3ff;color:#e9f6ff;font-weight:800;font-size:40px;white-space:nowrap;
  box-shadow:0 0 24px rgba(111,211,255,.45)}
.lab3d.on{transform:translate(-50%,-50%) scale(1);transition:none}
"""

JS3D = r"""
(function(){
const S=window.SPEC3D, W=1080, H=1920;
const R=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
R.setPixelRatio(1);R.setSize(W,H);R.domElement.id='gl';
document.body.insertBefore(R.domElement,document.querySelector('.stage'));
const scene=new THREE.Scene(), cam=new THREE.PerspectiveCamera(42,W/H,.05,200);
const col=c=>new THREE.Color(c);
const grad=(()=>{const d=new Uint8Array([90,170,255]);const t=new THREE.DataTexture(d,3,1,THREE.RedFormat);
  t.minFilter=t.magFilter=THREE.NearestFilter;t.needsUpdate=true;return t})();
const toon=c=>new THREE.MeshToonMaterial({color:col(c),gradientMap:grad});
const basic=(c,o)=>new THREE.MeshBasicMaterial(Object.assign({color:col(c)},o||{}));
const INK=basic('#15121c',{side:THREE.BackSide});
function mesh(geo,mat,x,y,z,outline){const m=new THREE.Mesh(geo,mat);m.position.set(x||0,y||0,z||0);
  if(outline){const o=new THREE.Mesh(geo,INK);o.scale.setScalar(1+outline);m.add(o)}return m}
function sprite(txt,size,color){const c=document.createElement('canvas');c.width=c.height=256;const g=c.getContext('2d');
  g.font='bold 200px "Noto Color Emoji","Apple Color Emoji","Segoe UI Emoji",sans-serif';g.textAlign='center';g.textBaseline='middle';
  g.fillStyle=color||'#fff';g.lineWidth=14;g.strokeStyle='#15121c';if(color)g.strokeText(txt,128,140);g.fillText(txt,128,140);
  const s=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c),transparent:true,depthTest:false}));
  s.scale.setScalar(size);s.renderOrder=10;return s}
function sign(txt,w,h,bg,fg){const c=document.createElement('canvas');c.width=1024;c.height=Math.round(1024*h/w);const g=c.getContext('2d');
  g.fillStyle=bg;g.fillRect(0,0,c.width,c.height);g.fillStyle=fg;g.font='900 '+Math.round(c.height*.62)+'px "Anton","DejaVu Sans",sans-serif';
  g.textAlign='center';g.textBaseline='middle';g.fillText(txt,c.width/2,c.height/2+4);
  return new THREE.Mesh(new THREE.PlaneGeometry(w,h),new THREE.MeshBasicMaterial({map:new THREE.CanvasTexture(c)}))}
const E=x=>x<0?0:x>1?1:1-Math.pow(1-x,3);
const lerp=(a,b,k)=>a+(b-a)*k;

/* ---------- characters ---------- */
const LOOK={guy:{skin:'#f2c29b',hair:'#3b2a20',top:'#3d7bff',legs:'#2b2f3a'},
  boss:{skin:'#e8b48e',hair:'#f2f2f2',top:'#4a4f5c',legs:'#34373f'},
  customer:{skin:'#c98e63',hair:'#ff7a1a',top:'#9b59ff',legs:'#2e2a3d'},
  bot:{skin:'#dfe6ef',hair:'#dfe6ef',top:'#c9d3df',legs:'#9aa6b5'},
  mom:{skin:'#f0bf95',hair:'#6b3e26',top:'#ff7aa2',legs:'#3a3550'},
  kid:{skin:'#f5c9a0',hair:'#2b1d14',top:'#ffcf3d',legs:'#3b6fd8'}};
function makeChar(kind,headset){
  const L=LOOK[kind],g=new THREE.Group(),C={kind,g};
  const bot=kind==='bot';
  const body=bot?mesh(new THREE.BoxGeometry(.66,.62,.48),toon(L.top),0,.78,0,.04)
                :mesh(new THREE.CapsuleGeometry(.3,.38,8,20),toon(L.top),0,.78,0,.05);
  g.add(body);C.body=body;
  if(kind==='boss'){body.add(mesh(new THREE.BoxGeometry(.16,.06,.05),toon('#ffffff'),0,.29,.29));
    const tie=mesh(new THREE.ConeGeometry(.07,.42,4),toon('#d62828'),0,.05,.31,.08);tie.rotation.x=Math.PI;body.add(tie)}
  if(bot){const p=mesh(new THREE.BoxGeometry(.36,.2,.05),basic('#1a2233'),0,.04,.25);body.add(p);
    p.add(mesh(new THREE.BoxGeometry(.24,.04,.02),basic('#38e8ff'),0,0,.03))}
  for(const s of[-1,1]){if(bot)continue;
    const leg=mesh(new THREE.CapsuleGeometry(.1,.3,6,12),toon(L.legs),s*.13,.24,0,.06);g.add(leg);
    const shoe=mesh(new THREE.SphereGeometry(.12,16,12),toon('#1f1f26'),s*.13,.05,.06);shoe.scale.set(1,.6,1.4);g.add(shoe)}
  if(bot){const base=mesh(new THREE.CylinderGeometry(.22,.3,.18,24),toon(L.legs),0,.32,0,.05);g.add(base);
    const glow=mesh(new THREE.SphereGeometry(.2,16,8),basic('#38e8ff',{transparent:true,opacity:.5}),0,.2,0);glow.scale.y=.3;g.add(glow)}
  C.arms=[];
  for(const s of[-1,1]){const piv=new THREE.Group();piv.position.set(s*(bot?.4:.36),1.0,0);
    const arm=mesh(new THREE.CapsuleGeometry(.085,.36,6,12),toon(L.top),0,-.25,0,.07);piv.add(arm);
    arm.add(mesh(new THREE.SphereGeometry(.1,16,12),toon(bot?'#9aa6b5':L.skin),0,-.24,0,.06));
    g.add(piv);C.arms.push(piv)}
  const head=new THREE.Group();head.position.set(0,1.5,0);g.add(head);C.head=head;
  const skinMat=toon(L.skin);C.skinMat=skinMat;C.skin=col(L.skin);
  if(bot){head.add(mesh(new THREE.BoxGeometry(.86,.66,.62),skinMat,0,0,0,.03));
    head.add(mesh(new THREE.BoxGeometry(.7,.48,.05),basic('#1a2233'),0,0,.3));
    const ant=mesh(new THREE.CylinderGeometry(.02,.02,.25,8),toon('#9aa6b5'),0,.45,0);head.add(ant);
    C.bulb=mesh(new THREE.SphereGeometry(.07,16,12),basic('#ff4d6d'),0,.6,0);head.add(C.bulb)}
  else head.add(mesh(new THREE.SphereGeometry(.42,32,24),skinMat,0,0,0,.035));
  // eyes
  C.eyes=[];C.pupils=[];C.lids=[];C.brows=[];
  for(const s of[-1,1]){
    const e=bot?mesh(new THREE.SphereGeometry(.085,20,14),basic('#38e8ff'),s*.16,.05,.33)
              :mesh(new THREE.SphereGeometry(.1,20,14),basic('#ffffff'),s*.15,.04,.35);
    e.scale.z=.5;head.add(e);C.eyes.push(e);
    const p=mesh(new THREE.SphereGeometry(bot?.035:.052,14,10),basic(bot?'#e8fdff':'#15121c'),0,0,.07);e.add(p);C.pupils.push(p);
    const lid=mesh(new THREE.SphereGeometry(.112,20,14,0,Math.PI*2,0,Math.PI/2),bot?basic('#1a2233'):skinMat,s*.15,.04,.35);
    lid.scale.z=.55;lid.rotation.x=-Math.PI/2+.0;head.add(lid);C.lids.push(lid);
    const b=mesh(new THREE.BoxGeometry(.17,.04,.03),basic(bot?'#38e8ff':(kind==='boss'?'#bdbdbd':'#2a1d16')),s*.15,.2,.38);head.add(b);C.brows.push(b)}
  if(kind==='guy')for(const s of[-1,1]){const r=mesh(new THREE.TorusGeometry(.13,.018,8,32),basic('#15121c'),s*.15,.04,.4);head.add(r)}
  if(kind==='guy')head.add(mesh(new THREE.BoxGeometry(.06,.018,.02),basic('#15121c'),0,.06,.41));
  C.mouth=mesh(new THREE.SphereGeometry(.1,20,14),basic(bot?'#38e8ff':'#5b1622'),0,-.17,bot?.31:.37);C.mouth.scale.set(1.2,.35,.35);head.add(C.mouth);
  if(!bot)for(const s of[-1,1])head.add(mesh(new THREE.SphereGeometry(.06,12,8),basic('#ff8a8a',{transparent:true,opacity:.45}),s*.27,-.08,.31));
  // hair
  if(kind==='guy'){const cap=mesh(new THREE.SphereGeometry(.45,32,16,0,Math.PI*2,0,Math.PI/2.1),toon(L.hair),0,.04,-.02,.03);cap.rotation.x=-.25;head.add(cap);
    for(let k=-2;k<=2;k++)head.add(mesh(new THREE.SphereGeometry(.12,12,10),toon(L.hair),k*.12,.33,.22))}
  if(kind==='boss'){for(const s of[-1,1])head.add(mesh(new THREE.SphereGeometry(.17,14,12),toon(L.hair),s*.36,.08,-.05,.05));
    head.add(mesh(new THREE.SphereGeometry(.14,14,12),toon(L.hair),0,.36,-.15,.05))}
  if(kind==='mom'){const cap=mesh(new THREE.SphereGeometry(.45,32,16,0,Math.PI*2,0,Math.PI/2),toon(L.hair),0,.03,-.03,.03);cap.rotation.x=-.3;head.add(cap);
    head.add(mesh(new THREE.SphereGeometry(.2,16,12),toon(L.hair),0,.42,-.18,.05));
    for(const s2 of[-1,1])head.add(mesh(new THREE.CapsuleGeometry(.1,.3,6,10),toon(L.hair),s2*.38,-.08,-.05,.05));
    for(const s2 of[-1,1])head.add(mesh(new THREE.SphereGeometry(.035,10,8),basic('#ffd166'),s2*.43,-.12,.05))}
  if(kind==='kid'){const cap=mesh(new THREE.SphereGeometry(.45,32,16,0,Math.PI*2,0,Math.PI/2.2),toon(L.hair),0,.05,-.02,.03);cap.rotation.x=-.2;head.add(cap);
    for(let k=0;k<5;k++){const sp=mesh(new THREE.ConeGeometry(.08,.22,8),toon(L.hair),(k-2)*.13,.42,.05,.06);sp.rotation.z=(k-2)*-.25;head.add(sp)}}
  if(kind==='customer')for(let k=0;k<14;k++){const a=k/14*Math.PI*2;
    head.add(mesh(new THREE.SphereGeometry(.16,12,10),toon(L.hair),Math.cos(a)*.38,.18+Math.abs(Math.sin(a))*.18,Math.sin(a)*.3-.08,.04))}
  if(headset&&!bot){const band=mesh(new THREE.TorusGeometry(.45,.03,8,32,Math.PI),basic('#22252e'),0,.02,0);head.add(band);
    for(const s of[-1,1])head.add(mesh(new THREE.CylinderGeometry(.1,.1,.08,16),basic('#22252e'),s*.44,0,0).rotateZ(Math.PI/2));
    const mic=mesh(new THREE.CylinderGeometry(.015,.015,.4,6),basic('#22252e'),-.3,-.2,.25);mic.rotation.set(.3,0,1.2);head.add(mic);
    head.add(mesh(new THREE.SphereGeometry(.04,10,8),basic('#ff4d6d'),-.13,-.24,.37))}
  // fx
  C.fx=new THREE.Group();head.add(C.fx);
  if(kind==='kid'){g.scale.setScalar(.7);head.scale.setScalar(1.25)}
  const shadow=mesh(new THREE.CircleGeometry(.45,32),basic('#000',{transparent:true,opacity:.22}),0,.005,0);shadow.rotation.x=-Math.PI/2;g.add(shadow);
  return C}

const MOODS={happy:{mouth:[1.3,.45],brow:[.0,.03],eye:1},shocked:{mouth:[.7,1.15],brow:[0,.08],eye:1.35},
  angry:{mouth:[1.1,.3],brow:[.45,-.03],eye:.9},panicking:{mouth:[.9,1.0],brow:[-.35,.06],eye:1.3},
  crying:{mouth:[1.1,.75],brow:[-.4,.03],eye:1},sleeping:{mouth:[.6,.3],brow:[0,0],eye:1},
  thinking:{mouth:[.6,.3],brow:[-.15,.06],eye:1},smug:{mouth:[.9,.25],brow:[.15,.02],eye:1},
  laughing:{mouth:[1.4,1.0],brow:[-.1,.05],eye:1},sweating:{mouth:[1.1,.3],brow:[-.3,.04],eye:1.1}};
function talkAmt(t){for(const w of WORDS){if(t>=w.s&&t<=w.e+.05)return .35+.65*Math.abs(Math.sin((t-w.s)*15))}return 0}
function fxSprite(C,txt,size){if(C.fx.children.length)return C.fx.children[0];const s=sprite(txt,size);C.fx.add(s);return s}
function animate(C,mood,talking,t,i){
  const M=MOODS[mood]||MOODS.happy,ph=i*1.7,bot=C.kind==='bot';
  const g=C.g;g.position.y=C.baseY+(bot?.08*Math.sin(t*2.2+ph):0);
  C.body.scale.y=1+.02*Math.sin(t*2.4+ph);
  let shake=0,bounce=0,armZ=[.12,.12],armX=[0,0],headTilt=.05*Math.sin(t*1.3+ph),headX=0;
  const tk=talking?talkAmt(t):0;
  if(talking)headX=.06*Math.sin(t*7);
  if(mood==='shocked'){bounce=.25*Math.max(0,Math.sin(Math.min(t,.5)/.5*Math.PI));armZ=[2.5,2.5];}
  if(mood==='panicking'){shake=.04*Math.sin(t*45);armZ=[2+.6*Math.sin(t*18),2+.6*Math.sin(t*18+2)];}
  if(mood==='angry'){shake=.02*Math.sin(t*38);armZ=[.5,.5];armX=[-.6,-.6];
    C.skinMat.color.copy(C.skin).lerp(col('#ff5b4a'),.35+.15*Math.sin(t*6))}
  if(mood==='laughing'){bounce=.06*Math.abs(Math.sin(t*9));armX=[-.9,-.9];armZ=[.5,.5];headTilt=-.15}
  if(mood==='thinking'){armZ=[.12,2.2];armX=[0,-.6];headTilt=.18}
  if(mood==='smug'){armZ=[-.6,-.6];armX=[-1.2,-1.2];headTilt=-.12}
  if(mood==='crying'){headTilt=.12*Math.sin(t*3);armX=[-1.6,-1.6];armZ=[.3,.3]}
  if(mood==='sleeping'){headTilt=.35;armZ=[.05,.05]}
  if(mood==='sweating'){shake=.012*Math.sin(t*30)}
  if(mood==='happy'){bounce=.04*Math.abs(Math.sin(t*4+ph))}
  if(talking&&mood==='happy')armZ=[.12,.6+.4*Math.sin(t*5)];
  g.position.x=C.baseX+shake;g.position.y+=bounce;
  C.arms.forEach((a,k)=>{a.rotation.z=(k?1:-1)*armZ[k];a.rotation.x=armX[k]});
  C.head.rotation.z=headTilt;C.head.rotation.x=headX;
  const es=M.eye*(mood==='shocked'?1+.1*Math.sin(t*20):1);C.eyes.forEach(e=>{e.scale.set(es,es,.5*es)});
  C.pupils.forEach(p=>{p.position.y=mood==='thinking'?.05:0;p.scale.setScalar(mood==='shocked'||mood==='panicking'?.6:1)});
  const blink=((t+ph)%3.1)<.12?1:0;
  const lid=mood==='sleeping'?1:mood==='smug'?.55:mood==='laughing'?.75:mood==='angry'?.3:blink;
  C.lids.forEach(l=>{l.visible=lid>0;l.scale.y=Math.max(.01,lid);l.rotation.x=-Math.PI/2+(1-lid)*.0});
  C.brows.forEach((b,k)=>{const s=k?-1:1;b.rotation.z=s*-M.brow[0]*(C.kind==='bot'?.5:1);b.position.y=.2+M.brow[1]+(mood==='smug'&&k?.05:0)});
  let mx=M.mouth[0],my=M.mouth[1];if(tk){my=Math.max(my*.6,.25+tk*.85);mx=lerp(mx,.9,.4)}
  if(mood==='crying'||mood==='panicking')my*=1+.15*Math.sin(t*25);
  C.mouth.scale.set(mx,my,.35);C.mouth.position.x=mood==='smug'?.06:0;
  if(C.bulb)C.bulb.material.color.set((t*2%1)<.5?'#ff4d6d':'#ffd166');
  // effects
  if(mood==='sleeping'){const z=fxSprite(C,'💤',.45);z.position.set(.45,.45+.12*((t*.8)%1),0);z.material.opacity=1-((t*.8)%1)*.6}
  // with the scene's icon next to them, their mood goes on the other side (and lower in a close-up, under the headline)
  const fx=window.ICON&&window.ICON.who===C?-1:1,fy=fx<0&&S.camera==='closeup'?.2:0;
  if(mood==='angry'){const z=fxSprite(C,'💢',.35);z.position.set(.42*fx,.42-fy,.1);z.scale.setScalar(.33+.05*Math.sin(t*12))}
  if(mood==='thinking'){const z=fxSprite(C,'❓',.4);z.position.set(.5*fx,.55-fy+.04*Math.sin(t*3),0)}
  if(mood==='shocked'){const z=fxSprite(C,'❗',.45);z.position.set(.45*fx,.6-fy*1.3,0);z.visible=t>.15}
  if(mood==='sweating'||mood==='panicking'){const z=fxSprite(C,'💦',.3);z.position.set(-.42,.25-.25*((t*1.2)%1),.1)}
  if(mood==='laughing'){const z=fxSprite(C,'😂',.35);z.position.set(.5*fx,.5-fy*1.2+.05*Math.sin(t*9),0)}
  if(mood==='crying'){if(!C.tears){C.tears=[];for(let k=0;k<8;k++){const d=mesh(new THREE.SphereGeometry(.035,10,8),basic('#58c4ff'));C.head.add(d);C.tears.push(d)}}
    C.tears.forEach((d,k)=>{const s=k%2?1:-1,u=((t*1.6+k*.27)%1);d.position.set(s*(.17+u*.25),-.02-u*.7,.33-u*.1)})}
}

/* ---------- sets ---------- */
function room(wall,floor){
  const f=mesh(new THREE.PlaneGeometry(30,30),toon(floor),0,0,0);f.rotation.x=-Math.PI/2;scene.add(f);
  scene.add(mesh(new THREE.PlaneGeometry(30,14),toon(wall),0,7,-3));}
function desk(x,z,screen){const d=new THREE.Group();d.position.set(x,0,z);
  d.add(mesh(new THREE.BoxGeometry(1.6,.08,.8),toon('#b07a4f'),0,.78,0,.02));
  for(const s of[-1,1])d.add(mesh(new THREE.BoxGeometry(.08,.78,.7),toon('#8a5d3b'),s*.74,.39,0));
  d.add(mesh(new THREE.BoxGeometry(.8,.5,.05),toon('#22252e'),0,1.12,-.15,.03));
  d.add(mesh(new THREE.PlaneGeometry(.72,.42),basic(screen||'#7fd6ff'),0,1.12,-.12));
  d.add(mesh(new THREE.BoxGeometry(.06,.3,.06),toon('#22252e'),0,.9,-.15));scene.add(d);return d}
function buildSet(s){
  if(s==='office'){scene.background=col('#cfe3f7');room('#dbe9f7','#c7b299');
    for(const x of[-1.6,1.6]){const w=mesh(new THREE.PlaneGeometry(1.3,1.6),basic('#9fd4ff'),x,2.6,-2.98);scene.add(w);
      const fr=mesh(new THREE.PlaneGeometry(1.45,1.75),basic('#ffffff'),x,2.6,-2.99);scene.add(fr);
      scene.add(mesh(new THREE.PlaneGeometry(.06,1.6),basic('#ffffff'),x,2.6,-2.97))}
    desk(-1.9,-1.6);desk(1.9,-1.6);
    const pot=mesh(new THREE.CylinderGeometry(.22,.17,.4,16),toon('#e2725b'),2.6,.2,-.9,.05);scene.add(pot);
    for(let k=0;k<5;k++)scene.add(mesh(new THREE.SphereGeometry(.22,14,10),toon('#3fae5a'),2.6+Math.cos(k)*.15,.6+k*.08,-.9+Math.sin(k)*.12,.05));
    const clock=mesh(new THREE.CircleGeometry(.28,32),basic('#ffffff'),0,2.45,-2.97);scene.add(clock);
    clock.add(mesh(new THREE.RingGeometry(.26,.3,32),basic('#22252e'),0,0,.001));
    window.CLOCKHAND=mesh(new THREE.PlaneGeometry(.03,.24),basic('#22252e'),0,0,.002);window.CLOCKHAND.geometry.translate(0,.11,0);clock.add(window.CLOCKHAND)}
  if(s==='callcenter'){scene.background=col('#2b2f4a');room('#3a4066','#555d7d');
    const sg=sign('HELP DESK',2.4,.5,'#ff4d6d','#ffffff');sg.position.set(0,2.55,-2.97);scene.add(sg);
    for(const row of[-2.4,-1.4])for(let k=-3;k<=3;k++){
      const x=k*1.25+(row>-2?.6:0);scene.add(mesh(new THREE.BoxGeometry(1.15,1.1,.08),toon('#8a93b8'),x,.55,row,.02));
      scene.add(mesh(new THREE.PlaneGeometry(.4,.26),basic(k%2?'#7fd6ff':'#a5ffcf'),x,1.25,row+.06));
      scene.add(mesh(new THREE.BoxGeometry(.44,.3,.04),toon('#22252e'),x,1.25,row+.02))}
    for(const x of[-2.2,2.2]){const l=mesh(new THREE.PlaneGeometry(1.4,.12),basic('#fff6c9'),x,5.2,-2.96);scene.add(l)}}
  if(s==='home'||s==='kitchen'){scene.background=col('#f3d9c4');room('#f2c9a8','#a7754f');
    const rug=mesh(new THREE.CircleGeometry(2.2,48),toon('#e9e2d0'),0,.01,.2);rug.rotation.x=-Math.PI/2;scene.add(rug);
    const couch=new THREE.Group();couch.position.set(0,0,-1.9);
    couch.add(mesh(new THREE.BoxGeometry(3.2,.5,.9),toon('#4f7cac'),0,.35,0,.02));
    couch.add(mesh(new THREE.BoxGeometry(3.2,.8,.3),toon('#4f7cac'),0,.8,-.35,.02));
    for(const s2 of[-1,1])couch.add(mesh(new THREE.BoxGeometry(.3,.7,.9),toon('#3f6890'),s2*1.6,.55,0,.02));scene.add(couch);
    const tv=mesh(new THREE.BoxGeometry(1.8,1.0,.06),toon('#15121c'),0,2.5,-2.95);scene.add(tv);
    scene.add(mesh(new THREE.PlaneGeometry(1.66,.88),basic('#7fd6ff'),0,2.5,-2.91));
    const lamp=mesh(new THREE.ConeGeometry(.35,.4,24,1,true),toon('#fff1b8'),2.5,1.9,-1.6,.03);scene.add(lamp);
    scene.add(mesh(new THREE.CylinderGeometry(.03,.03,1.7,8),toon('#22252e'),2.5,.85,-1.6))}
  if(s==='street'){scene.background=col('#ffb27a');scene.fog=new THREE.Fog(0xffb27a,10,26);
    const ground=mesh(new THREE.PlaneGeometry(40,40),toon('#6f7480'),0,0,0);ground.rotation.x=-Math.PI/2;scene.add(ground);
    const walk=mesh(new THREE.PlaneGeometry(40,2.2),toon('#d8d2c4'),0,.01,-2.4);walk.rotation.x=-Math.PI/2;scene.add(walk);
    for(let k=-6;k<=6;k++){const ln=mesh(new THREE.PlaneGeometry(.9,.12),basic('#ffe066'),k*2,.02,1.2);ln.rotation.x=-Math.PI/2;scene.add(ln)}
    const tones=['#f7a1c4','#7fd6ff','#ffd27f','#b8f2c2','#c9b6ff','#ff9f7f'];
    for(let k=-4;k<=4;k++){const h=2.6+((k*7+9)%5)*.7,b=mesh(new THREE.BoxGeometry(2.1,h,1.6),toon(tones[(k+9)%6]),k*2.4,h/2,-4.4,.02);scene.add(b);
      for(let r=0;r<Math.floor(h/.9);r++)for(const wx of[-.5,.5])scene.add(mesh(new THREE.PlaneGeometry(.42,.5),basic('#fff6d8'),k*2.4+wx,.8+r*.9,-3.59))}
    for(const x of[-3.4,3.4,-7,7]){const tr=mesh(new THREE.CylinderGeometry(.09,.13,2.8,10),toon('#8a5a3a'),x,1.4,-2.9,.02);tr.rotation.z=.08;scene.add(tr);
      for(let k=0;k<6;k++){const lf=mesh(new THREE.ConeGeometry(.16,1.3,8),toon('#2fa35a'),x+Math.cos(k)*.5,2.75,-2.9+Math.sin(k)*.5,.02);
        lf.rotation.set(Math.sin(k)*1.2,0,Math.cos(k)*1.2);scene.add(lf)}}
    const car=new THREE.Group();car.position.set(-2.6,0,.4);
    car.add(mesh(new THREE.BoxGeometry(2.2,.55,1.05),toon('#e63946'),0,.5,0,.02));car.add(mesh(new THREE.BoxGeometry(1.2,.45,.95),toon('#e63946'),-.1,.98,0,.02));
    car.add(mesh(new THREE.PlaneGeometry(1.1,.36),basic('#9fd4ff'),-.1,.98,.48));
    for(const wx of[-.7,.7])for(const wz of[-.52,.52]){const w=mesh(new THREE.CylinderGeometry(.24,.24,.18,18),toon('#22252e'),wx,.24,wz,.02);w.rotation.x=Math.PI/2;car.add(w)}
    scene.add(car);window.CAR=car}
  if(s==='store'){scene.background=col('#e8f4ff');room('#eef6ff','#cfd8e3');
    const boxes=['#ff595e','#ffca3a','#8ac926','#1982c4','#6a4c93','#ff924c'];
    for(const x of[-2.3,2.3])for(let r=0;r<4;r++){scene.add(mesh(new THREE.BoxGeometry(1.8,.06,.6),toon('#9aa5b1'),x,.35+r*.62,-2.5,.02));
      for(let k=0;k<5;k++)scene.add(mesh(new THREE.BoxGeometry(.26,.42,.3),toon(boxes[(k+r+(x>0?3:0))%6]),x-.7+k*.35,.6+r*.62,-2.45,.015))}
    const sg=sign('SUPERMARKET',2.6,.45,'#2a9d8f','#ffffff');sg.position.set(0,2.6,-2.97);scene.add(sg);
    scene.add(mesh(new THREE.BoxGeometry(1.4,.9,.6),toon('#f4a261'),0,.45,-1.9,.02))}
  if(s==='stage'){scene.background=col('#120d1f');room('#1d1430','#2a1f3d');
    const spot=mesh(new THREE.CircleGeometry(2.3,48),basic('#fff3c4',{transparent:true,opacity:.28}),0,.01,0);spot.rotation.x=-Math.PI/2;scene.add(spot);
    for(const s2 of[-1,1])for(let k=0;k<6;k++)scene.add(mesh(new THREE.CylinderGeometry(.28,.28,9,12),toon('#b3182f'),s2*(2.4+k*.35),4.5,-2.6+k*.1))}
  scene.add(new THREE.HemisphereLight(0xffffff,0x6b6f8a,1.6));
  const key=new THREE.DirectionalLight(0xffffff,2.2);key.position.set(3,6,5);scene.add(key);
  const rim=new THREE.DirectionalLight(0x9fd4ff,1.2);rim.position.set(-4,4,-3);scene.add(rim);
}

/* ---------- CAD cutaway ---------- */
function buildCutaway(){
  scene.background=col('#07101f');scene.fog=new THREE.Fog(0x07101f,9,22);
  const grid=new THREE.GridHelper(24,48,0x2b6ea8,0x15325a);grid.position.y=-2.6;scene.add(grid);
  scene.add(new THREE.HemisphereLight(0xcfe8ff,0x0b1426,1.4));
  const key=new THREE.DirectionalLight(0xffffff,1.6);key.position.set(4,6,6);scene.add(key);
  const D=Math.PI/180,parts=[];
  for(const p of S.parts){const s=p.size;let geo;
    if(p.shape==='box')geo=new THREE.BoxGeometry(s[0]||1,s[1]||s[0]||1,s[2]||s[0]||1);
    else if(p.shape==='cylinder')geo=new THREE.CylinderGeometry(s[0]||.5,s[0]||.5,s[1]||1,40);
    else if(p.shape==='sphere')geo=new THREE.SphereGeometry(s[0]||.5,32,20);
    else if(p.shape==='cone')geo=new THREE.ConeGeometry(s[0]||.5,s[1]||1,40);
    else if(p.shape==='gear'||p.shape==='fan'){geo=new THREE.CylinderGeometry(s[0]||.5,s[0]||.5,s[1]||.25,s[2]||14);geo.rotateX(Math.PI/2)}
    else if(p.shape==='coil'){const r=s[0]||.5,h=s[1]||1,n=s[2]||7,q=[];for(let k=0;k<=n*12;k++)q.push(new THREE.Vector3(r*Math.cos(k*D*30),h*(k/(n*12)-.5),r*Math.sin(k*D*30)));
      geo=new THREE.TubeGeometry(new THREE.CatmullRomCurve3(q),n*20,r*.12,8,false)}
    else if(p.shape==='pipe'){const q=p.points.length>1?p.points:[[0,-.5,0],[0,.5,0]];geo=new THREE.TubeGeometry(new THREE.CatmullRomCurve3(q.map(a=>new THREE.Vector3(a[0],a[1],a[2]))),64,s[0]||.15,16,false)}
    else geo=new THREE.TorusGeometry(s[0]||.6,s[1]||.12,16,64);
    const m=new THREE.Mesh(geo,p.solid?new THREE.MeshStandardMaterial({color:col(p.color),metalness:.5,roughness:.35})
      :new THREE.MeshStandardMaterial({color:col(p.color),transparent:true,opacity:.22,depthWrite:false,side:THREE.DoubleSide,metalness:.2,roughness:.4}));
    const edges=new THREE.LineSegments(new THREE.EdgesGeometry(geo,20),new THREE.LineBasicMaterial({color:col(p.solid?'#d9f1ff':p.color).lerp(col('#ffffff'),.5),transparent:true,opacity:.95}));
    m.add(edges);const holder=new THREE.Group();holder.position.fromArray(p.pos);holder.rotation.set(p.rot[0]*D,p.rot[1]*D,p.rot[2]*D);
    holder.add(m);scene.add(holder);parts.push({p,m,holder})}
  const glowTex=(()=>{const c=document.createElement('canvas');c.width=c.height=128;const g=c.getContext('2d');
    const r=g.createRadialGradient(64,64,0,64,64,64);r.addColorStop(0,'rgba(255,255,255,1)');r.addColorStop(.3,'rgba(255,255,255,.55)');r.addColorStop(1,'rgba(255,255,255,0)');
    g.fillStyle=r;g.fillRect(0,0,128,128);return new THREE.CanvasTexture(c)})();
  const flows=[];
  for(const f of S.flows){if(!f.points||f.points.length<2)continue;
    const curve=new THREE.CatmullRomCurve3(f.points.map(p=>new THREE.Vector3(p[0],p[1],p[2])));
    const tube=new THREE.Mesh(new THREE.TubeGeometry(curve,160,.045,10,false),basic(f.color,{transparent:true,opacity:.35,blending:THREE.AdditiveBlending,depthWrite:false}));
    scene.add(tube);const dots=[];
    for(let k=0;k<18;k++){const d=new THREE.Sprite(new THREE.SpriteMaterial({map:glowTex,color:col(f.color),blending:THREE.AdditiveBlending,depthWrite:false,transparent:true}));
      d.scale.setScalar(.34);scene.add(d);const core=mesh(new THREE.SphereGeometry(.045,10,8),basic('#ffffff'));d.add(core);core.scale.setScalar(1/.34);dots.push(d)}
    flows.push({f,curve,dots,tube})}
  const box=new THREE.Box3();parts.forEach(x=>box.expandByObject(x.holder));flows.forEach(x=>box.expandByObject(x.tube));
  if(box.isEmpty())box.set(new THREE.Vector3(-1,-1,-1),new THREE.Vector3(1,1,1));
  const sph=box.getBoundingSphere(new THREE.Sphere());window.CAD={parts,flows,sph};
}

/* ---------- labels (HTML, projected from 3D) ---------- */
const labels=[];
function addLabel(txt,obj,delay){const d=document.createElement('div');d.className='lab3d';d.textContent=txt;
  document.querySelector('.stage').appendChild(d);labels.push({d,obj,delay})}

/* ---------- build ---------- */
const chars=[];
if(S.mode==='skit'){buildSet(S.setting);
  const n=S.cast.length||1,xs=n===1?[0]:n===2?[-.72,.72]:[-1.15,0,1.15];
  S.cast.forEach((c,i)=>{const C=makeChar(c.kind,S.setting==='callcenter');C.baseX=xs[i];C.baseY=0;C.g.position.set(xs[i],0,0);
    C.g.rotation.y=n>1?-xs[i]*.28:0;scene.add(C.g);chars.push({C,mood:c.mood,talk:i===S.speaker})});
  if(S.icon){const close=S.camera==='closeup',c=close&&chars.find(c=>c.talk)||chars[0],s=sprite(S.icon,close?.42:n===3?.5:.7);
    s.at=[(c?c.C.baseX:0)+(close?.56:n===3?.57:.75),close?1.84:n===3?2.08:2];s.who=c&&c.C;scene.add(s);window.ICON=s}} // by the main character, or by whoever is in the close-up
else{buildCutaway();
  let k=0;for(const x of CAD.parts)if(x.p.label)addLabel(x.p.label,x.holder,.5+.45*k++);
  for(const x of CAD.flows)if(x.f.label)addLabel(x.f.label,{flowLabel:x},.5+.45*k++)}

/* ---------- camera ---------- */
function setCam(t){const dur=S.dur,u=Math.min(1,t/Math.max(.1,dur));
  if(S.mode!=='skit'){const r=CAD.sph.radius,c=CAD.sph.center;
    let d=r*4.4,a=-.45+.9*u,y=c.y+r*.45;
    if(S.camera==='push_in')d*=lerp(1.08,.9,E(u));
    if(S.camera==='low_angle')y=c.y-r*.3;
    if(S.camera==='whip')a+=1.4*(1-E(Math.min(1,t/.45)));
    cam.position.set(c.x+Math.sin(a)*d,y,c.z+Math.cos(a)*d);cam.lookAt(c.x,c.y+r*.08,c.z);return}
  const n=chars.length||1;let d=n===1?6.0:n===2?7.0:8.4,a=0,y=1.6,tx=0,ty=1.42;
  const sp=chars.find(c=>c.talk);
  if(S.camera==='push_in')d*=n===1?lerp(1,.8,E(u)):lerp(1.12,n===2?.94:1,E(u)); // closer, and the outer ones are cut off
  if(S.camera==='orbit')a=lerp(-.38,.38,u);
  if(S.camera==='whip')a=1.25*(1-E(Math.min(1,t/.4)));
  if(S.camera==='low_angle'){y=.35;ty=1.45;d*=n===3?1.02:.92}
  if(S.camera==='closeup'){const c=sp?sp.C:chars[0].C;tx=c.baseX;ty=1.5;y=1.6;d=lerp(4.3,3.8,E(u))}
  cam.position.set(tx+Math.sin(a)*d,y,Math.cos(a)*d);cam.lookAt(tx,ty,0);
  if(S.camera==='shake'){const k=Math.max(.3,1-u);cam.position.x+=.05*k*Math.sin(t*53);cam.position.y+=.04*k*Math.sin(t*41)}}

const v=new THREE.Vector3();
const prev=window.tick;
window.tick=function(t){prev(t);
  chars.forEach((c,i)=>animate(c.C,c.mood,c.talk,t,i));
  if(window.ICON){const I=window.ICON;I.position.set(I.at[0],I.at[1]+.05*Math.sin(t*3),.3);I.material.rotation=.12*Math.sin(t*4)}
  if(window.CLOCKHAND)window.CLOCKHAND.rotation.z=-t*1.5;
  if(window.CAD){for(const x of CAD.parts){const p=x.p;if(p.spin)x.m.rotation[['gear','fan','torus'].includes(p.shape)?'z':'y']=t*p.spin*Math.PI*2;
      if(p.move&&p.move.length===3){const k=Math.sin(t*p.speed*Math.PI*2);x.holder.position.set(p.pos[0]+p.move[0]*k,p.pos[1]+p.move[1]*k,p.pos[2]+p.move[2]*k)}}
    for(const x of CAD.flows){x.dots.forEach((d,k)=>{const u=((t*x.f.speed+k/x.dots.length)%1);x.curve.getPointAt(u,d.position);
      d.material.opacity=Math.min(1,Math.min(u,1-u)*8)})}}
  setCam(t);R.render(scene,cam);
  const placed=[];
  for(const L of labels){if(L.obj.flowLabel)L.obj.flowLabel.curve.getPointAt(.5,v);else L.obj.getWorldPosition(v);
    v.project(cam);let x=(v.x+1)/2*W,y=(1-v.y)/2*H;const w=L.d.offsetWidth||200,h=L.d.offsetHeight||60;
    x+=(x<W/2?-1:1)*(w/2+40);x=Math.max(w/2+20,Math.min(W-w/2-20,x));y=Math.max(720,y);
    for(let pass=0;pass<8;pass++)for(const q of placed){if(Math.abs(q.x-x)<(q.w+w)/2+10&&Math.abs(q.y-y)<(q.h+h)/2+8)y=q.y+(q.h+h)/2+10}
    placed.push({x,y,w,h});L.d.style.left=x+'px';L.d.style.top=y+'px';
    const k=E((t-L.delay)/.3);L.d.style.transform='translate(-50%,-50%) scale('+k+')'}
};
})();
"""


def spec(v, dur: float, speaker: str) -> dict:
    if v.layout == "skit3d":
        cast = list(v.cast or [v.who if v.who in ("guy", "boss") else "guy"])[:3]
        moods = [(v.moods[k] if k < len(v.moods) else (v.human if k == 0 else "happy")) for k in range(len(cast))]
        moods = [{"neutral": "happy", "deadpan": "smug", "confused": "thinking", "sad": "crying"}.get(m, m) for m in moods]  # this older look has fewer faces
        return {"mode": "skit", "cast": [{"kind": c, "mood": m} for c, m in zip(cast, moods)],
                "speaker": cast.index(speaker) if speaker in cast else -1, "setting": v.setting3d,
                "camera": v.camera, "icon": v.icon, "dur": dur}
    return {"mode": "cutaway", "parts": [p.model_dump() for p in v.parts[:30]],
            "flows": [f.model_dump() for f in v.flows[:4]], "camera": v.camera, "dur": dur}


def script_tag(v, dur: float, speaker: str) -> str:
    data = json.dumps(spec(v, dur, speaker)).replace("</", "<\\/")
    return f"<script>{_three()}</script><script>window.SPEC3D={data};{JS3D}</script>"
