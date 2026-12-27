import json

from trading.alerts import main, plan_alerts
from trading.review import read_orders


def order(s, side, qty, px, day, bot=True):
    return dict(id=f"{s}{side}{day}", symbol=s, side=side, cumulative_quantity=str(qty), average_price=str(px), state="filled",
                created_at=f"{day}T14:41:00Z", last_transaction_at=f"{day}T14:41:01Z", agent_initiated=bot)


def pos(s, qty, px):
    return dict(symbol=s, quantity=str(qty), average_buy_price=str(px))


def alert(i, s, kind, price, enabled=True):
    return dict(alert_id=str(i), symbol=s, condition_type=kind, condition=dict(target_price=str(price)), enabled=enabled)


def run(tmp_path, positions, orders, alerts):
    f = tmp_path / "o.json"; f.write_text(json.dumps(dict(data=dict(orders=orders))))
    return plan_alerts(positions, read_orders([str(f)]), alerts)


BUYS = [order("AMGN", "buy", .05, 470.87, "2026-12-24"), order("SNDK", "buy", .1, 85.30, "2026-12-24")]
HELD = [pos("AMGN", .05, 470.87), pos("SNDK", .1, 85.30)]


def test_new_positions_get_both_lines(tmp_path):
    out = run(tmp_path, HELD, BUYS, [])
    assert [(x["symbol"], x["condition_type"], x["threshold"]) for x in out["create"]] == [
        ("AMGN", "price_above", "489.70"), ("AMGN", "price_below", "423.78"), ("SNDK", "price_above", "88.71"), ("SNDK", "price_below", "76.77")]
    assert not out["pause"] and "AMGN above $489.70" in out["text"]


def test_nothing_to_do_when_alerts_exist_even_switched_off(tmp_path):
    a = [alert(1, "AMGN", "price_above", "489.7000"), alert(2, "AMGN", "price_below", 423.78, False), alert(3, "SNDK", "price_above", 88.71), alert(4, "SNDK", "price_below", 76.77)]
    out = run(tmp_path, HELD, BUYS, a)
    assert out == dict(ok=True, create=[], pause=[], text="Price alerts are up to date.")


def test_sold_stock_pauses_only_the_bots_own_alerts(tmp_path):
    a = [alert(3, "SNDK", "price_above", 88.71), alert(4, "SNDK", "price_below", 76.77, False), alert(5, "SNDK", "price_above", 100),
         alert(6, "SNDK", "rsi_above", 88.71), alert(7, "TSLA", "price_above", 88.71)]
    out = run(tmp_path, HELD[:1], BUYS + [order("SNDK", "sell", .1, 90, "2026-12-28")], a)
    assert [x["alert_id"] for x in out["pause"]] == ["3"] and {x["symbol"] for x in out["create"]} == {"AMGN"}


def test_bought_again_at_a_new_price(tmp_path):
    o = [BUYS[1], order("SNDK", "sell", .1, 90, "2026-12-28"), order("SNDK", "buy", .1, 95, "2026-12-29")]
    out = run(tmp_path, [pos("SNDK", .1, 95)], o, [alert(3, "SNDK", "price_above", 88.71)])
    assert [x["alert_id"] for x in out["pause"]] == ["3"] and [x["threshold"] for x in out["create"]] == ["98.80", "85.50"]


def test_sold_stock_is_recognised_when_the_shown_cost_was_rounded(tmp_path):
    o = [order("ABC", "buy", .1, 85.4951, "2026-12-24"), order("ABC", "sell", .1, 90, "2026-12-28")]      # shown as 85.50, so the alert sat at 88.92, not 88.91
    assert run(tmp_path, [pos("ABC", .1, 85.50)], o[:1], [])["create"][0]["threshold"] == "88.92"
    assert len(run(tmp_path, [], o, [alert(1, "ABC", "price_above", "88.92")])["pause"]) == 1


def test_the_owners_shares_and_unclear_positions_get_no_alerts(tmp_path):
    out = run(tmp_path, [pos("KO", 5, 60), pos("AMGN", 5, 300)], [order("KO", "buy", 5, 60, "2026-12-24", bot=False), BUYS[0]], [])
    assert not out["create"] and not out["pause"] and "AMGN" in out["text"]


def test_unreadable_answer_changes_nothing(tmp_path, capsys):
    for n, d in (("p", dict(data=dict(positions=HELD))), ("o", dict(data=dict(orders=BUYS))), ("a", dict(data=dict(alerts=[dict(symbol="SNDK")])))):
        (tmp_path / n).write_text(json.dumps(d))
    args = ["--positions", str(tmp_path / "p"), "--orders", str(tmp_path / "o"), "--alerts", str(tmp_path / "a")]
    assert main(args) == 1
    out = json.loads(capsys.readouterr().out); assert not out["ok"] and not out["create"] and not out["pause"]
    (tmp_path / "a").write_text(json.dumps(dict(data=dict(alerts=[]), guide="x")))
    assert main(args) == 0 and len(json.loads(capsys.readouterr().out)["create"]) == 4
