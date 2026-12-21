from content_agent import approval, engage, research, video
from content_agent.config import Config


def cfg(**over):
    raw = {"approval": {"mode": "auto_after", "auto_after_approvals": 3}, "hit_multiplier": 2.0, "flop_multiplier": 0.5}
    raw.update(over)
    return Config(raw)


def reel(account, views, url=None):
    return {"account": account, "views": views, "url": url or f"{account}-{views}", "caption": "", "video_url": None}


def test_outliers_use_each_accounts_own_median():
    reels = [reel("a", v) for v in (1000, 1100, 900, 1000, 1200, 15000)]
    reels += [reel("b", v) for v in (100_000, 90_000, 110_000, 95_000, 105_000, 400_000)]
    out = research.find_outliers(reels, multiplier=10, fallback_multiplier=3)
    assert [r["url"] for r in out] == ["a-15000"]  # b's 400k is only ~4x its normal


def test_outliers_fall_back_when_nothing_hits_10x():
    reels = [reel("a", v) for v in (1000, 1000, 1000, 1000, 1000, 4000)]
    out = research.find_outliers(reels, multiplier=10, fallback_multiplier=3)
    assert [r["url"] for r in out] == ["a-4000"]


def test_outliers_skip_accounts_with_too_few_reels():
    assert research.find_outliers([reel("a", 10), reel("a", 1000)], 10, 3) == []


def test_normalize_handles_apify_field_names():
    r = research.normalize({"ownerUsername": "x", "videoPlayCount": 123, "likesCount": 4, "url": "u"})
    assert (r["account"], r["views"], r["likes"]) == ("x", 123, 4)


def test_approval_until_streak_then_auto():
    c = cfg()
    assert approval.approval_required([], c)
    posts = [{"approval": "approve"}] * 2
    assert approval.approval_required(posts, c)
    posts = [{"approval": "approve"}] * 3
    assert not approval.approval_required(posts, c)


def test_a_skip_resets_the_streak():
    posts = [{"approval": "approve"}] * 3 + [{"approval": "skip"}]
    assert approval.approval_required(posts, cfg())


def test_approval_modes():
    assert approval.approval_required([{"approval": "approve"}] * 99, cfg(approval={"mode": "always"}))
    assert not approval.approval_required([], cfg(approval={"mode": "never"}))


def test_telegram_buttons_and_typed_replies():
    chat = "42"
    updates = [
        {"update_id": 1, "callback_query": {"id": "q", "data": "approve:2026-12-22", "message": {"chat": {"id": 42}}}},
        {"update_id": 2, "message": {"chat": {"id": 42}, "text": "skip"}},
        {"update_id": 3, "callback_query": {"id": "q2", "data": "approve:evil", "message": {"chat": {"id": 999}}}},
    ]
    d = approval.parse_updates(updates, chat, latest_pending="2026-12-23")
    assert d == {"2026-12-22": "approve", "2026-12-23": "skip"}


def test_hit_flop_classification():
    c = cfg()
    assert engage.classify(5000, None, c) == "baseline"
    assert engage.classify(2500, 1000, c) == "hit"
    assert engage.classify(400, 1000, c) == "flop"
    assert engage.classify(1000, 1000, c) == "normal"


def test_keyword_detection():
    assert engage.has_keyword("AGENT!", "AGENT")
    assert engage.has_keyword("pls send agent", "AGENT")
    assert not engage.has_keyword("agents are cool", "AGENT")


def test_captions_cover_the_whole_line_in_order():
    ev = video.caption_events("one two three four five six seven", 2.0, 5.0)
    assert ev[0][0] == 2.0 and abs(ev[-1][1] - 5.0) < 1e-9
    assert " ".join(t for _, _, t in ev) == "one two three four five six seven"
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(ev, ev[1:]))
