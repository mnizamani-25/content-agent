"""Posting to several platforms, and Buffer's side of it, without the internet."""
import base64
import datetime as dt
import json

import pytest

from content_agent import __main__ as cli, publishers, state
from content_agent.config import load_config
from content_agent.publishers import buffer, youtube


class FakeBuffer:
    """Just enough of Buffer: accounts, uploads, posts that take a moment to go out."""

    def __init__(self, *channels):
        self.channels = [{"id": f"c-{s}", "name": f"funbruh_{s}", "displayName": None, "service": s, "type": t, "isDisconnected": False, "isLocked": False, **more}
                         for s, t, more in channels]
        self.uploads, self.posts, self.fail = [], [], {}

    def post(self, url, json=None, data=None, headers=None, timeout=None):
        assert headers["Authorization"] == "Bearer key"
        if url == buffer.UPLOADS:
            meta = dict(x.split(" ") for x in headers["Upload-Metadata"].split(","))
            assert base64.b64decode(meta["organizationId"]).decode() == "org" and int(headers["Upload-Length"]) == len(data.read())
            self.uploads.append(base64.b64decode(meta["filename"]).decode())
            return Answer({"id": f"asset{len(self.uploads)}", "status": "processing"})
        q, v = json["query"], json["variables"]
        if "createPost" in q:
            p = v["in"]
            why = self.fail.get(p["channelId"])
            if why:
                return Answer({"data": {"createPost": {"__typename": "InvalidInputError", "message": why}}})
            self.posts.append({"id": f"p{len(self.posts)}", "status": "sending", "externalLink": None, "error": None, "in": p, "text": p["text"], "looks": 0})
            return Answer({"data": {"createPost": {"__typename": "PostActionSuccess", "post": {"id": self.posts[-1]["id"], "status": "sending"}}}})
        if "posts(" in q:
            only = v["in"]["filter"]["channelIds"]
            return Answer({"data": {"posts": {"edges": [{"node": p} for p in self.posts if p["in"]["channelId"] in only]}}})
        if "metrics" in q:
            return Answer({"data": {"post": {"metrics": [{"name": "Views", "type": "views", "value": 1200}, {"name": "Engagement rate", "type": "engagementRate", "value": 3.4},
                                                         {"name": "Likes", "type": "reactions", "value": 40}]}}})
        if "post(" in q:
            p = next(p for p in self.posts if p["id"] == v["id"])
            p["looks"] += 1
            if p["looks"] > 1:
                p.update(status="sent", externalLink=f"https://example.com/{p['in']['channelId']}")
            return Answer({"data": {"post": p}})
        if "assets(" in q:
            return Answer({"data": {"assets": {"edges": [{"node": {"id": v["ids"][0], "status": "ready"}}]}}})
        if "channels(" in q:
            return Answer({"data": {"channels": self.channels}})
        return Answer({"data": {"account": {"organizations": [{"id": "org"}]}}})


class Answer:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.ok, self.text = body, status, status < 400, json.dumps(body, default=str)

    def json(self):
        return self.body


@pytest.fixture
def buf(monkeypatch, tmp_path):
    def connect(*channels):
        fake = FakeBuffer(*channels)
        monkeypatch.setenv("BUFFER_API_KEY", "key")
        monkeypatch.setattr(buffer.requests, "post", fake.post)
        monkeypatch.setattr(buffer.time, "sleep", lambda s: None)
        buffer.accounts.cache_clear()
        buffer._upload.cache_clear()
        return fake

    for name in ("IG_USER_ID", "IG_ACCESS_TOKEN", "TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET", "TIKTOK_REFRESH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    yield connect
    buffer.accounts.cache_clear()
    buffer._upload.cache_clear()


IG, TT = ("instagram", "business", {}), ("tiktok", "account", {})


@pytest.fixture
def clip(tmp_path):
    (tmp_path / "v.mp4").write_bytes(b"video")
    return tmp_path / "v.mp4"


def test_one_upload_goes_to_both_platforms(buf, clip):
    b = buf(IG, TT)
    text = "He called tech support 😂\n\n#a #b #c #d #e #f #g"
    out = {n: buffer.publish(n, clip, text, 1200) for n in ("tiktok", "instagram")}
    assert out["tiktok"] == {"id": "p0", "url": "https://example.com/c-tiktok", "via": "buffer"} and out["instagram"]["url"] == "https://example.com/c-instagram"
    assert b.uploads == ["v.mp4"]  # not twice
    for p in b.posts:
        q = p["in"]
        assert (q["mode"], q["schedulingType"]) == ("shareNow", "automatic") and q["text"].endswith("#a #b #c #d #e")
        assert q["assets"] == [{"video": {"id": "asset1", "metadata": {"thumbnailOffset": 1200}}}]
    assert b.posts[0]["in"]["metadata"] == {"tiktok": {"isAiGenerated": True}}
    assert b.posts[1]["in"]["metadata"] == {"instagram": {"type": "reel", "shouldShareToFeed": True, "isAiGenerated": True}}


def test_a_second_try_never_posts_twice(buf, clip):
    b = buf(TT)
    first = buffer.publish("tiktok", clip, "Same words #x", 0)
    assert buffer.publish("tiktok", clip, "Same  words #x", 0) == first and len(b.posts) == 1
    buffer.publish("tiktok", clip, "Other words #x", 0)
    assert len(b.posts) == 2


@pytest.mark.parametrize("channel, words", [
    (("instagram", "profile", {}), "professional"), (("tiktok", "account", {"isDisconnected": True}), "reconnect"), (("tiktok", "account", {"isLocked": True}), "three accounts")])
def test_an_account_that_cant_post_says_what_to_do(buf, clip, channel, words):
    buf(channel)
    with pytest.raises(RuntimeError, match=words):
        buffer.publish(channel[0], clip, "x", 0)


def test_buffers_own_words_reach_the_owner(buf, clip, monkeypatch):
    b = buf(TT)
    b.fail["c-tiktok"] = "Daily limit reached"
    with pytest.raises(RuntimeError, match="Daily limit reached"):
        buffer.publish("tiktok", clip, "x", 0)
    monkeypatch.setattr(buffer.requests, "post", lambda *a, **k: Answer({"errors": [{"message": "Not authorized"}]}, 401))
    buffer.accounts.cache_clear()
    with pytest.raises(RuntimeError, match="BUFFER_API_KEY is wrong, was deleted or has run out"):
        buffer.accounts()


def test_views_come_back(buf):
    buf(TT)
    assert buffer.stats("p0") == {"views": 1200, "likes": 40}


def test_nothing_is_asked_without_a_key(monkeypatch):
    monkeypatch.delenv("BUFFER_API_KEY", raising=False)
    monkeypatch.setattr(buffer.requests, "post", lambda *a, **k: pytest.fail("no key, no calls"))
    assert not buffer.connected("tiktok") and publishers.way("instagram") in ("", "direct")


# ----- posting to several places -----
@pytest.fixture
def post(monkeypatch, clip):
    cfg = load_config()
    day = cfg.now().date().isoformat()
    for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"):
        monkeypatch.setenv(k, "x")
    monkeypatch.setattr(cli, "_ensure_video", lambda p: clip)
    monkeypatch.setattr(state, "save_posts", lambda p: None)
    monkeypatch.setattr(youtube, "publish", lambda *a, **k: {"id": "yt", "url": "https://youtu.be/yt"})
    said = []
    monkeypatch.setattr(cli.approval, "notify", said.append)
    return cfg, {"id": day, "date": day, "status": "approved", "video": {"youtube_title": "Title", "caption": "Words #x", "cover_ms": 0}, "platforms": {}}, said


def test_one_platform_saying_no_doesnt_hold_up_the_others(buf, post):
    cfg, p, said = post
    b = buf(IG, TT)
    b.fail["c-tiktok"] = "TikTok is having a day"
    assert cli._post_approved(cfg, [p], every=True) == 0
    assert p["status"] == "posted" and set(p["platforms"]) == {"youtube", "instagram"} and "having a day" in p["post_errors"]["tiktok"]
    assert "youtu.be/yt" in said[0] and "tiktok said no" in said[0]
    b.fail.clear()
    assert cli._post_approved(cfg, [p], every=True) == 0  # the next run only does what's missing
    assert set(p["platforms"]) == {"youtube", "instagram", "tiktok"} and not p["post_errors"] and len(b.posts) == 2
    assert said[1].startswith("Also out now: Title") and "youtu.be" not in said[1]
    assert not cli._unfinished(cfg, [p])


def test_videos_nobody_approves_go_out_one_per_slot_and_never_at_night(post, monkeypatch):
    cfg, p, said = post
    day, base = p["date"], cfg.now()
    made = [{**p, "id": f"{day}-{i}", "approval": "auto", "platforms": {}} for i in (1, 2)]
    tapped = {**p, "id": f"{day}-3", "approval": "approve", "platforms": {}}
    out = []
    for hour in (1, 6, 11, 12, 13, 15, 16, 18):
        monkeypatch.setattr(type(cfg), "now", lambda self, h=hour: base.replace(hour=h, minute=5))
        cli._post_approved(cfg, made + ([tapped] if hour >= 13 else []), every=False)
        out.append([q["id"][-1] for q in [*made, tapped] if q["status"] == "posted"])
    assert out == [[], [], [], ["1"], ["1", "3"], ["1", "3"], ["1", "2", "3"], ["1", "2", "3"]]  # a tap still goes right away
    assert not cli.approval.approval_required([], cfg)  # what the owner asked for


def test_we_stop_trying_after_a_while(buf, post):
    cfg, p, said = post
    buf(TT).fail["c-tiktok"] = "No"
    for _ in range(8):
        cli._post_approved(cfg, [p], every=True)
    assert p["tries"] == 4 and "stopped trying" in said[-1] and len(said) == 2


def test_campaign_clips_only_go_to_one_account(buf, post):
    cfg, p, _ = post
    b = buf(IG, TT)
    p["campaign"] = "A campaign"
    cli._post_approved(cfg, [p], every=True)
    assert set(p["platforms"]) == {"youtube"} and not b.posts


def test_when_nothing_works_the_run_fails_and_says_so_once(post, monkeypatch, tmp_path):
    cfg, p, said = post
    monkeypatch.delenv("BUFFER_API_KEY", raising=False)
    monkeypatch.setenv("GITHUB_ENV", str(tmp_path / "env"))
    monkeypatch.setattr(youtube, "publish", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("quota")))
    assert cli._post_approved(cfg, [p], every=True) == 1
    assert p["status"] == "approved" and "quota" in said[0] and (tmp_path / "env").read_text() == "TOLD=1\n"


def test_the_approval_message_says_what_a_tap_does_and_what_else_is_waiting(monkeypatch, tmp_path):
    from content_agent import approval

    def post(i, status="awaiting_approval"):
        return {"id": i, "status": status, "plan": {"topic": f"Topic {i}", "style": "Midnight"}, "video": {"seconds": 20, "caption": "Hi #fun", "youtube_title": f"Title {i}"}}

    sent = {}
    monkeypatch.setattr(approval, "_api", lambda method, data=None, files=None: sent.update(data))
    monkeypatch.setattr(approval, "secret", lambda name: "1")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    approval.send_for_approval(post("d"), video, [post("a"), post("b", "posted"), post("d")])
    assert "tap ✅ and it's posted right away" in sent["caption"] and "• Title a (a)" in sent["caption"] and "Title b" not in sent["caption"] and "Title d" not in sent["caption"]
    assert "approve:d" in sent["reply_markup"] and "skip:d" in sent["reply_markup"]
    approval.send_for_approval(post("d"), video)
    assert "still waiting" not in sent["caption"]


@pytest.fixture
def channel(monkeypatch):
    """A pretend YouTube channel, and scripts/channel.py to work on it."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("channel", Path(__file__).resolve().parent.parent / "scripts/channel.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    there = {i: {"id": i, "snippet": {"title": t, "channelId": c}, "statistics": {"viewCount": n}}
             for i, t, c, n in (("tracked", "Desk", "us", "9"), ("extra", "Desk", "us", "0"), ("busy", "Desk", "us", "5000"), ("theirs", "Song", "them", "1"))}
    log = []

    class Api:
        def __init__(self, *call):
            self.call = call

        def __getattr__(self, name):
            return lambda **kw: Api(*self.call, (name, kw))

        def execute(self):
            what, (verb, kw) = self.call[0][0], self.call[1]
            if what == "channels":
                return {"items": [{"id": "us"}]}
            if verb == "delete":
                log.append(("gone", kw["id"]))
                return there.pop(kw["id"])
            return {"items": [there[i] for i in kw["id"].split(",") if i in there]}

    posts = [{"id": "p1", "platforms": {"youtube": {"id": "tracked", "url": "u"}}, "video": {"youtube_title": "Desk", "caption": "Hi"}}, {"id": "p2", "platforms": {}}]
    monkeypatch.setattr(tool.youtube, "_service", lambda *a, **k: Api())
    monkeypatch.setattr(tool.youtube, "publish", lambda v, t, d, replaces="": log.append(("up", t, replaces)) or {"id": "new", "url": "new-url"})
    monkeypatch.setattr(tool.state, "posts", lambda: posts)
    monkeypatch.setattr(tool.state, "save_posts", lambda p: log.append(("saved", p[0]["platforms"]["youtube"]["id"])))
    return tool, log


def test_only_extra_copies_come_down(channel):
    tool, log = channel
    assert tool.remove(["extra", "unknown"], 100) == ["Removed the extra copy of “Desk” (extra, 0 views).", "unknown is already gone."] and log == [("gone", "extra")]
    for ids, words in ((["tracked"], "copy we track"), (["busy"], "5000 views"), (["theirs"], "isn't on our channel")):
        with pytest.raises(SystemExit, match=words):
            tool.remove(ids, 100)
    assert log == [("gone", "extra")], "nothing else was touched"


def test_a_swap_puts_the_new_one_up_first(channel, tmp_path):
    tool, log = channel
    said = tool.swap("p1", tmp_path / "better.mp4")
    assert log == [("up", "Desk", "tracked"), ("saved", "new"), ("gone", "tracked")] and "new-url" in said[0] and "9 views" in said[0]
    with pytest.raises(SystemExit, match="isn't on YouTube"):
        tool.swap("p2", tmp_path / "better.mp4")


def test_moving_to_comedy_keeps_the_title_and_words(channel, monkeypatch):
    from types import SimpleNamespace as NS

    tool, _ = channel

    videos = {i: {"id": i, "snippet": {"channelId": "us", "title": "T" + i, "description": "D", "tags": ["x"], "categoryId": c, "thumbnails": {}}} for i, c in (("a", "28"), ("b", "23"))}
    sent = []

    def update(part, body):
        sent.append(body)
        videos[body["id"]]["snippet"].update(body["snippet"])
        return NS(execute=lambda: {})

    api = NS(channels=lambda: NS(list=lambda **k: NS(execute=lambda: {"items": [{"id": "us"}]})),
             videos=lambda: NS(list=lambda **k: NS(execute=lambda: {"items": list(videos.values())}), update=update))
    monkeypatch.setattr(tool.youtube, "_service", lambda *a, **k: api)
    monkeypatch.setattr(tool.state, "posts", lambda: [{"platforms": {"youtube": {"id": i}}} for i in videos] + [{"platforms": {}}])
    assert tool.to_comedy() == ["1 videos moved to Comedy. 2 of 2 are there now."]
    assert sent == [{"id": "a", "snippet": {"title": "Ta", "description": "D", "tags": ["x"], "categoryId": "23"}}]


def test_a_spare_video_fills_a_slot_that_stayed_empty_for_two_hours(post, monkeypatch):
    cfg, p, said = post
    base = cfg.now()
    old = (base - dt.timedelta(days=5)).date().isoformat()
    gone = {**p, "id": "gone", "status": "spare", "date": (base - dt.timedelta(days=29)).date().isoformat(), "platforms": {}}  # its file is deleted by now
    kept = [{**p, "id": f"{old}-spare-{i}", "status": "spare", "date": old, "platforms": {}} for i in (1, 2)]
    out = []
    for hour in (11, 12, 13, 14, 15, 16, 17):
        monkeypatch.setattr(type(cfg), "now", lambda self, h=hour: base.replace(hour=h, minute=5))
        cli._post_approved(cfg, [gone, *kept], every=False)
        out.append([x["status"] for x in kept].count("posted"))
    assert out == [0, 0, 0, 1, 1, 1, 1] and gone["status"] == "spare" and kept[0]["was_spare"]


def test_older_videos_go_to_tiktok_one_a_day_and_never_to_youtube_again(buf, post, monkeypatch):
    cfg, p, said = post
    b = buf(TT)
    monkeypatch.setattr(cli, "_save_now", lambda *a: None)
    monkeypatch.setattr(youtube, "publish", lambda *a, **k: pytest.fail("it's on YouTube already"))
    a, c = ({**p, "id": i, "status": "posted", "platforms": {"youtube": {"id": i}}, "video": {**p["video"], "caption": f"Words of {i}"}} for i in "ac")
    cfg.raw = {**cfg.raw, "again": ["a", "c"], "again_from": "2026-12-28", "again_hour": 14}
    start = dt.datetime(2026, 12, 27, 14, 5, tzinfo=cfg.now().tzinfo)
    seen = []
    for hours in (0, 23, 24, 25, 48, 72):
        monkeypatch.setattr(type(cfg), "now", lambda self, h=hours: start + dt.timedelta(hours=h))
        cli._post_again(cfg, [a, c])
        seen.append(["tiktok" in x["platforms"] for x in (a, c)])
    assert seen == [[False] * 2, [False] * 2, [True, False], [True, False], [True, True], [True, True]]
    assert [q["text"] for q in b.posts] == ["Words of a", "Words of c"] and len(said) == 2


def test_an_older_video_tiktok_wont_take_is_left_after_three_days(buf, post, monkeypatch):
    cfg, p, said = post
    buf(TT).fail["c-tiktok"] = "No thanks"
    monkeypatch.setattr(cli, "_save_now", lambda *a: None)
    a = {**p, "id": "a", "status": "posted", "platforms": {"youtube": {"id": "a"}}}
    cfg.raw = {**cfg.raw, "again": ["a"], "again_from": "2026-12-28", "again_hour": 14}
    for day in range(5):
        monkeypatch.setattr(type(cfg), "now", lambda self, d=day: dt.datetime(2026, 12, 28 + d if d < 4 else 28, 15, tzinfo=dt.timezone.utc) if d < 4 else dt.datetime(2027, 1, 2, 15, tzinfo=dt.timezone.utc))
        cli._post_again(cfg, [a])
    assert a["again"]["tries"] == 3 and len(said) == 3


# ----- a second YouTube channel -----
def test_a_second_channel_has_its_own_login_and_hours(buf, post, monkeypatch):
    cfg, p, said = post
    b, base, went = buf(TT), cfg.now(), []
    monkeypatch.setattr(youtube, "publish", lambda *a, **k: (went.append((youtube.token_name(), k["category"])), {"id": "yt", "url": "u"})[1])
    cfg.raw = {**cfg.raw, "again_from": None}
    main = {**p, "id": "m", "approval": "auto", "platforms": {}}
    how = {**p, "id": "h", "approval": "auto", "platforms": {}, "channel": "how"}

    def at(hour):
        monkeypatch.setattr(type(cfg), "now", lambda self: base.replace(hour=hour, minute=5))
        cli._post_approved(cfg, [main, how], every=False)
        return main["status"], how["status"]

    monkeypatch.delenv("YT_REFRESH_TOKEN_HOW", raising=False)
    assert at(12) == ("posted", "approved") and at(14) == ("posted", "approved")  # nobody is signed in there yet
    monkeypatch.setenv("YT_REFRESH_TOKEN_HOW", "y")
    assert at(13) == ("posted", "approved") and at(14) == ("posted", "posted")
    assert went == [("YT_REFRESH_TOKEN", youtube.COMEDY), ("YT_REFRESH_TOKEN_HOW", youtube.TECH)]
    assert set(main["platforms"]) == {"youtube", "tiktok"} and set(how["platforms"]) == {"youtube"} and len(b.posts) == 1


def test_never_the_wrong_channel(monkeypatch):
    from content_agent import check
    for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"):
        monkeypatch.setenv(k, "x")
    monkeypatch.delenv("YT_REFRESH_TOKEN_HOW", raising=False)
    youtube.use("how")
    with pytest.raises(RuntimeError, match="isn't saved yet"):
        youtube._service()
    monkeypatch.setattr(check, "_one_channel", lambda y: (f"channel {y.token_name()}", "same"))
    assert "Wait, That's How?: login not saved yet" in check._youtube(load_config())
    monkeypatch.setenv("YT_REFRESH_TOKEN_HOW", "y")
    with pytest.raises(RuntimeError, match="login for the same channel"):
        check._youtube(load_config())
    youtube.use("")
