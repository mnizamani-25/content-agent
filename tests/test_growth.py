"""Our own winners, the tactics we compare, and the first comment under a video."""
from datetime import datetime, timedelta, timezone

import pytest

from content_agent import __main__ as cli, engage, growth, publishers, state
from content_agent.config import load_config

NOW = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)


def post(i, views, days=1, **more):
    return {"id": i, "status": "posted", "posted_at": (NOW - timedelta(days=days)).isoformat(), "video": {"youtube_title": f"Title {i}", "seconds": 26},
            "numbers": {"views": views, "likes": views // 100, "comments": 1}, "script": {"scenes": [{"narration": f"Line of {i}"}]}, "platforms": {"youtube": {"id": f"yt-{i}"}}} | more


USUAL = [post(f"u{n}", v) for n, v in enumerate((900, 1000, 1000, 1100, 950))]


def test_a_winner_gets_two_follow_ups_and_then_its_enough():
    dead, big, old = post("dead", 3), post("big", 5000), post("old", 9000, days=20)
    posts = [*USUAL, dead, big, old]
    assert growth.usual(posts) == 1000  # the one nobody was shown doesn't pull it down
    assert [w["id"] for w in growth.winners(posts, NOW)] == ["big"]
    assert "Make a follow-up today" in (text := growth.section(posts, NOW)) and "Line of big" in text and "5.0 times" in text
    one = post("f1", 10, follow_up_of="big")
    assert growth.winners([*posts, one, post("t", 10, follow_up_of="big", status="dry_run")], NOW)[0]["follow_ups_made"] == 1
    assert not growth.winners([*posts, one, post("f2", 10, follow_up_of="big", status="approved")], NOW)


def test_no_winner_without_enough_videos_to_compare():
    assert growth.usual(USUAL[:4]) is None and not growth.winners([*USUAL[:3], post("big", 9999)], NOW)
    assert "No runaway winner" in growth.section(USUAL, NOW) and "tactic is `guess`" in growth.section([], NOW)


def test_every_tactic_gets_its_turn():
    posts, seen = [], []
    for n in range(10):
        seen.append(growth.next_tactic(posts))
        posts.append(post(str(n), 100, tactic=seen[-1]))
    assert sorted(seen[:5]) == sorted(growth.TACTICS) and seen[:5] == seen[5:]
    assert growth.next_tactic([post("t", 1, tactic="guess", status="dry_run")]) == "guess"  # a test video isn't a turn
    lines = growth.by_tactic([post("a", 1000, tactic="duck", retention={"average_percent_viewed": 80.0}), post("b", 3, tactic="duck")])
    assert lines == ["duck: 1 videos, 10.0 likes and 1.0 comments per 1,000 views, 80% watched"]


def test_openings_are_ranked_by_who_stayed():
    first = lambda s: {"scenes": [{"narration": s, "visual": {"headline": s.upper()}}]}  # noqa: E731
    posts = [post(n, 500, retention={"stayed_past_the_start": n + "%"}, script=first(f"line {n}")) for n in ("23", "55", "9")] + [post("no", 500)]
    assert [x.split()[0] for x in growth.openings(posts)] == ["55%", "23%", "9%"]
    text = growth.section(posts, NOW)
    assert "swiping away" in text and "LINE 55" in text and "swiping away" not in growth.section(posts[:2], NOW)


def test_numbers_are_read_in_one_request(monkeypatch):
    saved, asked = [], []
    posts = [post("a", 0), post("b", 0), post("c", 0, status="approved", platforms={})]
    monkeypatch.setattr(state, "posts", lambda: posts)
    monkeypatch.setattr(state, "save_posts", saved.append)
    monkeypatch.setattr(engage, "feature_ready", lambda f: True)
    monkeypatch.setattr(engage.youtube, "stats_many", lambda ids: (asked.append(ids), {"yt-a": {"views": 7, "likes": 1, "comments": 0}})[1])
    assert engage.refresh_numbers(load_config()) == 1 and asked == [["yt-a", "yt-b"]] and posts[0]["numbers"]["views"] == 7 and saved


@pytest.mark.parametrize("works", [True, False])
def test_the_first_comment_never_holds_up_a_video(monkeypatch, works):
    said = []

    def comment(video, text):
        if not works:
            raise RuntimeError("comments are off")
        said.append((video, text))
        return "c1"

    monkeypatch.setattr(publishers.youtube, "comment", comment)
    p = post("a", 0, first_comment="Team mom or team kid?")
    cli._first_comment(p)
    cli._first_comment(p) if works else None
    assert said == ([("yt-a", "Team mom or team kid?")] if works else []) and p.get("handled_comment_ids", []) == (["c1"] if works else [])  # once, and we don't answer ourselves
    cli._first_comment(q := post("b", 0))
    assert "commented" not in q["platforms"]["youtube"]
