from datetime import datetime, timedelta, timezone

import pytest

from trading.crypto import bot

NOW = datetime(2026, 12, 28, 12, 5, tzinfo=timezone.utc)
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")


def bars(step, **coins):
    end = NOW.replace(minute=0, hour=0) if step.days else NOW.replace(minute=0)
    return [{"bars": {c + "/USD": [{"t": iso(end - step * (len(p) - i)), "c": x} for i, x in enumerate(p)] for c, p in coins.items()}}]


UP = [100 + i for i in range(150)]; DIP = UP[:-3] + [235, 225, 215]; DOWN = UP[::-1]; D, H = timedelta(days=1), timedelta(hours=1)
FLAT = [100 + i % 2 for i in range(60)]


def order(c, side="buy", px=100., ago=H * 3, rule="quick", status="filled"):
    t = iso(NOW - ago); return dict(client_order_id=f"{rule}-x-{c}", symbol=c + "/USD", side=side, status=status, filled_qty="1" if status == "filled" else "0", filled_avg_price=str(px), filled_at=t, submitted_at=t)


def go(daily, hourly=None, positions=(), orders=(), paper=True, cash=1000):
    return bot.plan({"cash": str(cash)}, bars(D, **daily), bars(H, **(hourly or {"BTC": FLAT})), [dict(symbol=c + "USD", qty=q) for c, q in positions], list(orders), NOW, paper)


def test_main_buys_a_dip_only_while_bitcoin_trends_up():
    assert [(b["symbol"], b["rule"]) for b in go(dict(BTC=UP, ETH=DIP))["buys"]] == [("ETH/USD", "main")]
    assert go(dict(BTC=DOWN, ETH=DIP))["buys"] == []


def test_real_money_is_refused():
    r = go(dict(BTC=UP, ETH=DIP), paper=False); assert not r["ok"] and not r["buys"] and not r["sells"]


def test_quick_buys_hourly_dips_and_respects_slots_and_cash():
    h = {c: FLAT[:-3] + [97, 94, 91] for c in ("SOL", "XRP", "ETH", "LINK")}
    assert len(go(dict(BTC=DOWN), h)["buys"]) == 3
    assert len(go(dict(BTC=DOWN), h, cash=20)["buys"]) == 1


@pytest.mark.parametrize("last,why", [(103., "took profit"), (96., "stopped the loss")])
def test_quick_sells(last, why):
    r = go(dict(BTC=DOWN), dict(SOL=FLAT + [last]), [("SOL", ".99")], [order("SOL")]); assert [(s["qty"], s["why"]) for s in r["sells"]] == [(".99", why)]


def test_time_limit_sells_even_without_a_price():
    r = go(dict(BTC=DOWN), None, [("SOL", "1")], [order("SOL", ago=H * 13)]); assert r["sells"][0]["why"] == "held long enough"


def test_owner_coins_and_open_orders_are_left_alone():
    h = dict(SOL=FLAT[:-3] + [97, 94, 91]); mine = dict(order("SOL"), client_order_id="hand-made")
    assert go(dict(BTC=DOWN), h, [("SOL", "1")], [mine])["sells"] == go(dict(BTC=DOWN), h, [("SOL", "1")], [mine])["buys"] == []
    assert go(dict(BTC=DOWN), h, (), [order("SOL", status="new")])["buys"] == []


def test_no_second_buy_on_the_same_bar():
    h = dict(SOL=FLAT[:-3] + [97, 94, 91]); done = [order("SOL", ago=timedelta(minutes=4)), order("SOL", "sell", ago=timedelta(minutes=2))]
    assert go(dict(BTC=DOWN), h, (), done)["buys"] == []


def test_stale_or_unfinished_bars_do_not_trade():
    b = bars(H, SOL=FLAT[:-3] + [97, 94, 91]); b[0]["bars"]["SOL/USD"].append({"t": iso(NOW.replace(minute=0)), "c": 200.})
    assert bot.read_bars(b, H, NOW)["SOL"][-1][1] == 91
    late = bot.plan({"cash": "1000"}, bars(D, BTC=DOWN), b, [], [], NOW + H * 6, True); assert late["buys"] == []


def test_too_little_history_stops():
    assert not go(dict(BTC=UP[:50]))["ok"]


def test_quick_trades_stop_when_the_trial_ends(monkeypatch):
    monkeypatch.setattr(bot, "TRIAL_END", NOW); h = dict(SOL=FLAT[:-3] + [97, 94, 91])
    assert go(dict(BTC=DOWN), h)["buys"] == []
    assert go(dict(BTC=DOWN), None, [("SOL", "1")], [order("SOL")])["sells"][0]["why"] == "the trial is over"


def test_score_counts_the_fee():
    done = bot.score([order("SOL", px=10), order("SOL", "sell", px=11, ago=H), dict(order("BTC"), client_order_id="test-1")])
    assert done == [("quick", "SOL", pytest.approx(11 * .9975 - 10))]


def test_answers_come_from_fresh_paper_calls_only(tmp_path):
    import json
    from trading.crypto import run
    big = tmp_path / "big.txt"; big.write_text(json.dumps({"data": {"bars": {}, "x": 1}})); L = []
    def call(i, name, text, ago=1, **inp):
        t = (NOW - timedelta(minutes=ago)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        L.extend([dict(timestamp=t, message=dict(content=[dict(type="tool_use", id=i, name=name, input=inp)])), dict(timestamp=t, message=dict(content=[dict(type="tool_result", tool_use_id=i, content=text)]))])
    call("a", "mcp__Alpaca-Paper-Trading__get_account_info", '{"data": {"cash": "5"}}'); call("b", run.PAPER + "get_crypto_bars", f"Error: too long. Output has been saved to {big}.\nFormat", timeframe="1Day")
    call("c", "mcp__Alpaca_Live_MCP__get_orders", '{"data": {"result": []}}'); call("d", run.PAPER + "get_all_positions", '{"data": {"result": []}}', ago=40)
    f = tmp_path / "s.jsonl"; f.write_text("\n".join(map(json.dumps, L)))
    got = run.answers(f, NOW); assert got == {"get_account_info": {"cash": "5"}, "1Day": {"bars": {}, "x": 1}}
    assert not run.report(NOW, got)["ok"]
