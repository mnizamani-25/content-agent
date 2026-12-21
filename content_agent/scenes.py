"""Scene specs (what the script agent writes) and the HTML that animates them.

Every scene is a 1080x1920 web page built from one of a few layouts, animated with CSS.
render.py records it frame by frame, so videos cost nothing to make: no AI video credits.
"""
from __future__ import annotations

import html
import json
import re
from typing import Literal

from pydantic import BaseModel, Field

Layout = Literal["title", "big_number", "chat", "list", "compare", "app", "chart", "quote"]
Mood = Literal["happy", "shocked", "thinking", "smug", "sad", "none"]


class ChatMessage(BaseModel):
    from_me: bool
    text: str


class SceneVisual(BaseModel):
    layout: Layout
    headline: str  # big on-screen text, max ~8 words. Wrap 1-2 key words in *asterisks* to color them.
    subtext: str = ""
    icon: str = ""  # one emoji, for title layouts
    number: str = ""  # big_number, e.g. "$10,000", "73%", "4.2x"
    items: list[str] = Field(default_factory=list)  # list/compare(left)/chart labels/app response lines
    right_items: list[str] = Field(default_factory=list)  # compare (right side)
    left_label: str = ""
    right_label: str = ""
    values: list[float] = Field(default_factory=list)  # chart bar values, same order as items
    messages: list[ChatMessage] = Field(default_factory=list)  # chat
    prompt: str = ""  # app: what gets typed into the AI box
    mascot: Mood = "happy"


LAYOUT_GUIDE = """Each scene's `visual` picks ONE layout:
- title: headline + one big emoji `icon`. Use for hooks, reveals and punchlines.
- big_number: a stat that counts up. `number` like "$10,000" or "73%", `subtext` says what it means.
- chat: 2-4 text-message bubbles (`messages`, from_me true/false, max 12 words each). Great for skits and "I let AI text..." stories.
- list: 2-4 short `items` (max 5 words each) that pop in with checkmarks.
- compare: `left_label` vs `right_label` (e.g. "Most people" vs "You"), 2-3 `items` (left) and `right_items` (right).
- app: a generic AI assistant window: `prompt` gets typed, then 1-3 response lines in `items`. Never name or imitate a real app's branding.
- chart: 3-5 bars, `items` = labels, `values` = numbers. Only real, sourced numbers.
- quote: one short line of text typed out in big letters (in `headline`).
Headline max ~8 words. Mark 1-2 key words with *asterisks* to highlight them.
`mascot` is the channel's little robot's reaction: happy, shocked, thinking, smug, sad, or none.
Use a different layout from the previous scene when you can; variety keeps people watching."""


def _e(s: str) -> str:
    return html.escape(s or "", quote=True)


def _rich(s: str) -> str:
    """Escape text and turn *word* into highlighted spans, split into animated words."""
    out, i = [], 0
    for part in re.split(r"(\*[^*]+\*)", s or ""):
        if not part:
            continue
        hl = part.startswith("*") and part.endswith("*")
        for word in part.strip("*").split():
            cls = "w hl" if hl else "w"
            out.append(f'<span class="{cls}" style="animation-delay:{0.12 + i * 0.07:.2f}s">{_e(word)}</span>')
            i += 1
    return " ".join(out)


def _number_parts(s: str) -> tuple[str, float, str, int]:
    m = re.search(r"-?\d[\d,]*\.?\d*", s or "")
    if not m:
        return s, 0.0, "", 0
    num = m.group(0).replace(",", "")
    decimals = len(num.split(".")[1]) if "." in num else 0
    return s[: m.start()], float(num), s[m.end():], decimals


MASCOT = """
<div class="bot mood-{mood}">
  <div class="antenna"><i></i></div>
  <div class="head"><div class="face">
    <div class="eye l"></div><div class="eye r"></div><div class="mouth"></div>
  </div></div>
  <div class="body"><div class="arm l"></div><div class="arm r"></div><div class="chest"></div></div>
  {bubble}
</div>"""


def _mid(v: SceneVisual, dur: float) -> str:
    L = v.layout
    if L == "title":
        return f'<div class="icon pop" style="animation-delay:.35s">{_e(v.icon) or "✨"}</div>'
    if L == "big_number":
        pre, num, suf, dec = _number_parts(v.number)
        return (f'<div class="numwrap pop"><div class="num" data-pre="{_e(pre)}" data-to="{num}" data-suf="{_e(suf)}" '
                f'data-dec="{dec}">{_e(v.number)}</div>'
                f'<div class="numlabel rise" style="animation-delay:.9s">{_e(v.subtext)}</div></div>')
    if L == "chat":
        n = max(1, len(v.messages))
        step = max(0.5, (dur - 0.6) / (n + 0.5))
        bubbles = "".join(
            f'<div class="bub {"me" if m.from_me else "them"} pop" style="animation-delay:{0.3 + k * step:.2f}s">{_e(m.text)}</div>'
            for k, m in enumerate(v.messages[:4]))
        return f'<div class="chat"><div class="chathead"><span class="dot"></span>Messages</div>{bubbles}</div>'
    if L == "list":
        n = max(1, len(v.items))
        step = max(0.35, (dur - 0.8) / (n + 0.5))
        rows = "".join(f'<div class="row slide" style="animation-delay:{0.4 + k * step:.2f}s"><b>✓</b><span>{_e(t)}</span></div>'
                       for k, t in enumerate(v.items[:4]))
        return f'<div class="list">{rows}</div>'
    if L == "compare":
        lrows = "".join(f'<div class="crow">✗ {_e(t)}</div>' for t in v.items[:3])
        rrows = "".join(f'<div class="crow">✓ {_e(t)}</div>' for t in v.right_items[:3])
        return (f'<div class="compare"><div class="col left slide" style="animation-delay:.3s"><h3>{_e(v.left_label or "Before")}</h3>{lrows}</div>'
                f'<div class="vs pop" style="animation-delay:.6s">VS</div>'
                f'<div class="col right slide" style="animation-delay:{min(1.2, dur / 3):.2f}s"><h3>{_e(v.right_label or "After")}</h3>{rrows}</div></div>')
    if L == "app":
        type_end = 0.4 + len(v.prompt) / 28
        lines = "".join(f'<div class="resp rise" style="animation-delay:{type_end + 0.3 + k * 0.45:.2f}s">{_e(t)}</div>'
                        for k, t in enumerate(v.items[:3]))
        return (f'<div class="app pop"><div class="bar"><i></i><i></i><i></i><span>AI assistant</span></div>'
                f'<div class="input"><span class="type" data-start="0.4" data-text="{_e(v.prompt)}"></span><span class="caret">|</span></div>'
                f'{lines}</div>')
    if L == "chart":
        vals = v.values[: len(v.items)] or [1]
        top = max(vals) or 1
        bars = "".join(
            f'<div class="barcol"><div class="val rise" style="animation-delay:{0.9 + k * 0.15:.2f}s">{val:g}</div>'
            f'<div class="bar grow" style="height:{max(4, 100 * val / top):.0f}%;animation-delay:{0.3 + k * 0.15:.2f}s"></div>'
            f'<div class="lab">{_e(lab)}</div></div>'
            for k, (lab, val) in enumerate(zip(v.items[:5], vals)))
        return f'<div class="chart">{bars}</div>'
    if L == "quote":
        return ""
    return ""


def scene_html(v: SceneVisual, theme: dict, words: list[dict], dur: float, index: int, total: int) -> str:
    """words: [{"w": "Hello", "s": 0.1, "e": 0.4}] relative to the scene start."""
    big = v.layout in ("title", "quote")
    headline = (f'<div class="headline quote"><span class="type" data-start="0.2" data-text="{_e(v.headline.replace("*", ""))}"></span></div>'
                if v.layout == "quote" else f'<div class="headline">{_rich(v.headline)}</div>')
    sub = f'<div class="sub rise" style="animation-delay:.6s">{_e(v.subtext)}</div>' if v.subtext and v.layout != "big_number" else ""
    bubble = '<div class="think pop" style="animation-delay:.4s">…</div>' if v.mascot == "thinking" else ""
    mascot = "" if v.mascot == "none" else MASCOT.format(mood=v.mascot, bubble=bubble)
    progress = f'<div class="progress"><i style="width:{100 * (index + 1) / total:.1f}%"></i></div>'
    return PAGE.format(
        css=CSS, bg1=theme["bg1"], bg2=theme["bg2"], text=theme["text"], accent=theme["accent"],
        accent2=theme["accent2"], card=theme["card"], muted=theme.get("muted", "rgba(127,127,127,.8)"),
        cap=theme.get("caption", "#ffffff"), capline=theme.get("caption_outline", "#000000"),
        topcls="top big" if big else "top", headline=headline, sub=sub, mid=_mid(v, dur),
        mascot=mascot, progress=progress, words=json.dumps(words), js=JS,
    )


PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
:root{{--bg1:{bg1};--bg2:{bg2};--text:{text};--accent:{accent};--accent2:{accent2};--card:{card};--muted:{muted};--cap:{cap};--capline:{capline}}}
{css}</style></head><body>
<div class="bg"></div><div class="grid"></div>
<div class="stage">
  <div class="{topcls}">{headline}{sub}</div>
  <div class="mid">{mid}</div>
  <div class="caps"></div>
  {mascot}
  {progress}
</div>
<script>window.WORDS={words};{js}</script></body></html>"""

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1080px;height:1920px;overflow:hidden}
body{font-family:'Inter','Inter Display','DejaVu Sans',sans-serif;color:var(--text);background:var(--bg1)}
.bg{position:absolute;inset:0;background:radial-gradient(1200px 900px at 20% 10%,var(--bg2),transparent 70%),
  radial-gradient(900px 900px at 90% 80%,color-mix(in srgb,var(--accent2) 22%,transparent),transparent 70%),var(--bg1)}
.grid{position:absolute;inset:-160px;opacity:.10;background-image:linear-gradient(var(--text) 2px,transparent 2px),
  linear-gradient(90deg,var(--text) 2px,transparent 2px);background-size:80px 80px;animation:drift 8s linear infinite}
@keyframes drift{to{transform:translate(80px,80px)}}
.stage{position:absolute;inset:0;animation:enter .45s cubic-bezier(.2,.9,.3,1) both}
@keyframes enter{from{transform:scale(1.07);filter:blur(14px);opacity:0}to{transform:none;filter:none;opacity:1}}
.top{position:absolute;left:70px;right:70px;top:230px;height:430px;display:flex;flex-direction:column;justify-content:flex-end;overflow:hidden}
.top.big{height:520px}
.headline{font-weight:900;font-size:104px;line-height:1.04;letter-spacing:-3px}
.headline .w{display:inline-block;animation:wordin .5s cubic-bezier(.2,1.5,.4,1) both}
.headline .hl{color:var(--accent)}
.headline.quote{font-size:92px}
@keyframes wordin{from{transform:translateY(60px) scale(.8);opacity:0}to{transform:none;opacity:1}}
.sub{margin-top:24px;font-size:46px;font-weight:600;color:var(--muted)}
.mid{position:absolute;left:60px;right:60px;top:700px;height:520px;display:flex;align-items:center;justify-content:center}
.pop{animation:pop .55s cubic-bezier(.2,1.6,.4,1) both}
@keyframes pop{from{transform:scale(.3);opacity:0}to{transform:none;opacity:1}}
.rise{animation:rise .5s ease-out both}
@keyframes rise{from{transform:translateY(40px);opacity:0}to{transform:none;opacity:1}}
.slide{animation:slide .5s cubic-bezier(.2,1.2,.4,1) both}
@keyframes slide{from{transform:translateX(-120px);opacity:0}to{transform:none;opacity:1}}
.grow{animation:grow .8s cubic-bezier(.2,1,.3,1) both;transform-origin:bottom}
@keyframes grow{from{transform:scaleY(0)}to{transform:none}}
.icon{font-size:300px;line-height:1;filter:drop-shadow(0 30px 40px rgba(0,0,0,.35))}
.icon.pop{animation:pop .6s cubic-bezier(.2,1.6,.4,1) both,float 2.4s ease-in-out .9s infinite alternate}
@keyframes float{to{transform:translateY(-26px) rotate(-4deg)}}
.numwrap{text-align:center}
.num{font-size:220px;font-weight:900;letter-spacing:-8px;color:var(--accent);text-shadow:0 20px 60px color-mix(in srgb,var(--accent) 40%,transparent)}
.numlabel{font-size:50px;font-weight:700;margin-top:10px}
.chat{width:860px;background:var(--card);border-radius:48px;padding:36px;box-shadow:0 30px 80px rgba(0,0,0,.25)}
.chathead{font-size:34px;font-weight:700;color:var(--muted);margin-bottom:22px;display:flex;align-items:center;gap:14px}
.chathead .dot{width:22px;height:22px;border-radius:50%;background:var(--accent)}
.bub{max-width:78%;font-size:42px;font-weight:600;line-height:1.2;padding:22px 30px;border-radius:36px;margin:14px 0;width:fit-content}
.bub.them{background:color-mix(in srgb,var(--text) 14%,transparent);border-bottom-left-radius:10px}
.bub.me{margin-left:auto;background:var(--accent);color:var(--bg1);border-bottom-right-radius:10px}
.list{width:900px}
.row{display:flex;align-items:center;gap:30px;background:var(--card);border-radius:34px;padding:28px 36px;margin:18px 0;font-size:52px;font-weight:800}
.row b{flex:none;width:76px;height:76px;border-radius:50%;background:var(--accent);color:var(--bg1);display:flex;align-items:center;justify-content:center;font-size:44px}
.compare{display:flex;align-items:center;gap:20px;width:960px}
.col{flex:1;border-radius:36px;padding:30px;min-height:420px;background:var(--card)}
.col h3{font-size:44px;font-weight:900;margin-bottom:20px}
.col.right{background:var(--accent);color:var(--bg1)}
.col.left{opacity:.85}
.crow{font-size:38px;font-weight:700;margin:16px 0;line-height:1.15}
.vs{font-size:56px;font-weight:900;color:var(--accent2)}
.app{width:900px;background:var(--card);border-radius:40px;overflow:hidden;box-shadow:0 30px 80px rgba(0,0,0,.3)}
.app .bar{display:flex;gap:12px;align-items:center;padding:24px 30px;background:color-mix(in srgb,var(--text) 10%,transparent)}
.app .bar i{width:22px;height:22px;border-radius:50%;background:var(--accent2)}
.app .bar i:nth-child(2){background:var(--accent)}.app .bar i:nth-child(3){background:var(--muted)}
.app .bar span{margin-left:16px;font-size:30px;font-weight:700;color:var(--muted)}
.input{margin:30px;padding:26px 30px;border-radius:28px;border:4px solid var(--accent);font-size:44px;font-weight:600;min-height:110px}
.caret{color:var(--accent);animation:blink .9s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
.resp{margin:0 30px 22px;font-size:40px;font-weight:600;line-height:1.25;padding-left:24px;border-left:8px solid var(--accent2)}
.chart{display:flex;align-items:flex-end;gap:34px;height:480px;width:900px}
.barcol{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%}
.barcol .bar{width:100%;border-radius:22px 22px 8px 8px;background:var(--accent)}
.barcol:nth-child(even) .bar{background:var(--accent2)}
.val{font-size:42px;font-weight:900;margin-bottom:12px}
.lab{font-size:32px;font-weight:700;margin-top:14px;text-align:center;color:var(--muted)}
.caps{position:absolute;left:50px;right:50px;top:1255px;text-align:center;font-weight:900;font-size:76px;
  text-transform:uppercase;line-height:1.1;letter-spacing:-1px;color:var(--cap);
  text-shadow:0 0 2px var(--capline),0 6px 0 var(--capline),4px 4px 0 var(--capline),-4px 4px 0 var(--capline),4px -4px 0 var(--capline),-4px -4px 0 var(--capline)}
.caps span{display:inline-block;margin:0 .14em}
.caps .on{color:var(--accent);transform:scale(1.12)}
.progress{position:absolute;left:0;right:0;top:0;height:10px;background:rgba(127,127,127,.25)}
.progress i{display:block;height:100%;background:var(--accent)}
/* mascot */
.bot{position:absolute;left:90px;top:1450px;width:220px;height:300px;animation:bob 1.6s ease-in-out infinite alternate}
@keyframes bob{to{transform:translateY(-16px)}}
.antenna{position:absolute;left:104px;top:0;width:12px;height:46px;background:var(--text)}
.antenna i{position:absolute;left:-12px;top:-24px;width:36px;height:36px;border-radius:50%;background:var(--accent2)}
.head{position:absolute;left:10px;top:40px;width:200px;height:150px;border-radius:40px;background:var(--accent2);box-shadow:inset 0 -12px 0 rgba(0,0,0,.15)}
.face{position:absolute;inset:22px;border-radius:26px;background:#141414}
.eye{position:absolute;top:30px;width:30px;height:40px;border-radius:12px;background:#fff;animation:blinkeye 3.2s infinite}
.eye.l{left:36px}.eye.r{right:36px}
@keyframes blinkeye{0%,92%,100%{transform:scaleY(1)}95%{transform:scaleY(.1)}}
.mouth{position:absolute;left:50%;bottom:14px;width:46px;height:20px;margin-left:-23px;border:6px solid #fff;border-top:none;border-radius:0 0 30px 30px}
.body{position:absolute;left:40px;top:196px;width:140px;height:96px;border-radius:30px;background:var(--accent2)}
.chest{position:absolute;left:46px;top:26px;width:48px;height:48px;border-radius:50%;background:var(--accent)}
.arm{position:absolute;top:12px;width:30px;height:84px;border-radius:16px;background:var(--accent2);transform-origin:top center}
.arm.l{left:-36px;transform:rotate(18deg)}.arm.r{right:-36px;transform:rotate(-18deg)}
.mood-happy .arm.r{animation:wave .5s ease-in-out infinite alternate}
@keyframes wave{from{transform:rotate(-150deg)}to{transform:rotate(-110deg)}}
.mood-shocked .eye{height:52px;width:40px;border-radius:50%;top:22px}
.mood-shocked .mouth{width:40px;height:40px;margin-left:-20px;border:6px solid #fff;border-radius:50%;bottom:8px}
.mood-shocked .arm.l{transform:rotate(150deg)}.mood-shocked .arm.r{transform:rotate(-150deg)}
.mood-thinking .eye{height:22px;top:22px}
.mood-thinking .mouth{width:30px;height:0;border-width:6px 0 0 0;border-radius:0;margin-left:-15px;bottom:22px}
.mood-thinking .arm.r{transform:rotate(-140deg)}
.mood-smug .eye{height:16px;top:44px;border-radius:8px}
.mood-smug .mouth{width:40px;border-radius:0 0 30px 0;margin-left:-10px}
.mood-sad .eye{height:28px;top:40px}
.mood-sad .mouth{border-top:6px solid #fff;border-bottom:none;border-radius:30px 30px 0 0;bottom:18px}
.mood-sad .arm.l,.mood-sad .arm.r{transform:rotate(4deg)}
.think{position:absolute;left:210px;top:-10px;font-size:64px;font-weight:900;background:var(--card);border-radius:30px;padding:0 20px 18px;color:var(--text)}
"""

JS = r"""
function contentH(box){let s=0;for(const c of box.children){const cs=getComputedStyle(c);
  s+=c.offsetHeight+parseFloat(cs.marginTop)+parseFloat(cs.marginBottom)}return s}
function tooWide(el){for(const w of el.querySelectorAll('.w,.type')){if(w.offsetLeft+w.offsetWidth>el.clientWidth+2)return true}return false}
function fit(el,min){let fs=parseFloat(getComputedStyle(el).fontSize);const box=el.parentElement;
  while((contentH(box)>box.clientHeight||tooWide(el))&&fs>min){fs-=4;el.style.fontSize=fs+'px'}}
function fitAll(){document.querySelectorAll('.type').forEach(t=>{t.textContent=t.dataset.text});
  const h=document.querySelector('.headline');if(h)fit(h,52);
  document.querySelectorAll('.bub,.row,.crow,.resp').forEach(e=>{let fs=parseFloat(getComputedStyle(e).fontSize);
    while(e.scrollWidth>e.clientWidth+2&&fs>26){fs-=2;e.style.fontSize=fs+'px'}});
  const mid=document.querySelector('.mid');const inner=mid&&mid.firstElementChild;
  if(inner){let s=1;while(inner.offsetHeight*s>mid.clientHeight&&s>.6){s-=.05}inner.style.zoom=s}
  document.querySelectorAll('.type').forEach(t=>{t.textContent=''})}
function chunks(words){const out=[];let cur=[];words.forEach((w,i)=>{cur.push(i);
  if(cur.length>=3||/[.,!?;:]$/.test(w.w)){out.push(cur);cur=[]}});if(cur.length)out.push(cur);return out}
const CH=chunks(WORDS);
function fmt(n,d){return n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})}
window.tick=function(t){
  const caps=document.querySelector('.caps');let idx=-1;
  for(let i=0;i<WORDS.length;i++){if(t>=WORDS[i].s)idx=i}
  if(idx<0){caps.innerHTML=''}else{const c=CH.find(c=>c.includes(idx));
    caps.innerHTML=c.map(i=>'<span class="'+(i===idx?'on':'')+'">'+WORDS[i].w.replace(/[&<>]/g,'')+'</span>').join(' ')}
  document.querySelectorAll('.num').forEach(n=>{const to=parseFloat(n.dataset.to),d=+n.dataset.dec;
    const p=Math.min(1,Math.max(0,(t-.35)/1.3)),e=1-Math.pow(1-p,3);
    n.textContent=n.dataset.pre+fmt(to*e,d)+n.dataset.suf});
  document.querySelectorAll('.type').forEach(el=>{const st=parseFloat(el.dataset.start||0),txt=el.dataset.text;
    el.textContent=txt.slice(0,Math.max(0,Math.floor((t-st)*28)))});
};
"""
