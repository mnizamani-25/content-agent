"""LIKE, COMMENT, FOLLOW in the last seconds."""
from types import SimpleNamespace as NS

from content_agent.studio import director


def scene(a, b, **visual):
    return {"start": a, "end": b, "solid": True, "words": [], "visual": {"card": "", "headline": "", **visual}}


def test_it_comes_at_the_very_end_and_gets_out_of_the_way():
    script = NS(ask="Team mom or team kid?", soundtrack="")
    ev = director.reminder(script, [scene(0, 3), scene(3, 24), scene(24, 26)])
    assert len(ev) == 7 and "0:00:23.40" in ev[0] and "Team mom or team kid?" in ev[0] and all("0:00:26.00" in e for e in ev)
    assert [w for w in ("LIKE", "COMMENT", "FOLLOW") if any(e.endswith(w) for e in ev)] == ["LIKE", "COMMENT", "FOLLOW"] and "\\\\" not in "".join(ev)
    late = director.reminder(script, [scene(0, 3), scene(3, 23), scene(23, 26, card="5 minutes later")])
    assert "0:00:24.55" in late[0]  # after the card
    assert director.reminder(NS(ask="", soundtrack=""), [scene(0, 3), scene(3, 26)])[0].endswith("44")  # no question: just the three
    assert not director.reminder(NS(ask="x", soundtrack="song.mp3"), [scene(0, 3), scene(3, 26)])
