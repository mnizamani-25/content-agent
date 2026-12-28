from content_agent import approval, engage
from content_agent.config import Config


def cfg(**over):
    raw = {"approval": {"mode": "auto_after", "auto_after_approvals": 3}, "hit_multiplier": 2.0, "flop_multiplier": 0.5}
    raw.update(over)
    return Config(raw)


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
