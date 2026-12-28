import pytest

from content_agent import moments

GOOD = {"title": "The corner taken quickly", "match": "Liverpool v Barcelona, 2019", "hook": "Barcelona turned their backs.",
        "beats": ["a", "b", "c"], "sources": ["https://one.example/a", "https://two.example/b"]}


def test_only_new_and_sourced_moments_join_the_list(tmp_path, monkeypatch):
    monkeypatch.setattr(moments, "LIST", tmp_path / "moments.json")
    assert [m.title for m in moments.add([GOOD, {**GOOD, "title": "The Corner, taken quickly!"}])] == [GOOD["title"]]
    assert moments.add([GOOD]) == [] and len(moments.saved()) == 1
    for bad in ({"sources": ["https://one.example/a", "https://one.example/b"]}, {"hook": "this opening line is much much too long to say"}):
        with pytest.raises(ValueError):
            moments.add([{**GOOD, "title": "Another one", **bad}])
    assert GOOD["hook"] in moments.message([moments.Moment(**GOOD)])
