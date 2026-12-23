import datetime
import json

import numpy as np
import pytest

from trading import stocks
from trading.check import look
from trading.daily import plan
from trading.review import read_orders
from trading.stocks import decide, picks, prepare, simulate

CFG = {"live_start": "2026-01-01", "halt_drawdown": 0.15, "halt_reset_date": None,
       "deposit_rule": {"lookback_days": 14, "min_closed_trades": 3, "min_win_rate": 0.6, "max_drawdown": 0.05, "suggest_amount": 25}}


def market(n=420, seed=3):
    """Made-up prices for every stock in the pool: mostly rising, with noise."""
    g = np.random.default_rng(seed); days = np.busday_offset("2025-04-01", np.arange(n), roll="forward").astype(str); bars = {}
    for k, s in enumerate(["SPY"] + stocks.POOL):
        c = 100 * np.exp(np.cumsum(g.normal(0.001, 0.02, n))); o = np.r_[c[0], c[:-1]] * (1 + g.normal(0, 0.003, n))
        bars[s] = [[d, o[i], max(o[i], c[i]) * 1.005, min(o[i], c[i]) * 0.995, c[i], 1e6 * (k + 1)] for i, d in enumerate(days)]
    return bars, [str(d) for d in days]


@pytest.fixture(scope="module")
def world():
    bars, days = market(); u = prepare(bars)
    day = next(d for d in reversed(days[:-25]) if len(picks(u, d)[0]) >= 4)
    return bars, days, u, day


def cut(bars, day):
    return {s: [r for r in v if r[0] <= day] for s, v in bars.items()}


def test_picks_pass_every_filter_and_ignore_the_future(world):
    bars, _, u, day = world; found, pool = picks(u, day)
    assert pool == 100 and [z[0] for z in found] == sorted((z[0] for z in found), reverse=True)
    assert all(f["rsi2"] < 30 and f["adx"] > 20 and f["mom"] > 0 for _, _, f in found)
    assert [z[:2] for z in picks(prepare(cut(bars, day)), day)[0]] == [z[:2] for z in found]


def test_buys_respect_slots_cash_and_cap(world):
    _, _, u, day = world
    out = decide(u, {}, 75.0, day)
    assert 1 <= len(out["buys"]) <= 3 and all(10 * 0.99 <= b["dollars"] <= 25 for b in out["buys"])
    assert all(b["dollars"] <= stocks.MAX_ORDER for b in decide(u, {}, 5000.0, day)["buys"])
    assert decide(u, {}, 2.0, day, unsettled=73.0)["buys"] == []
    assert decide(u, {}, 75.0, day, halted=True)["buys"] == []
    first = out["buys"][0]["symbol"]
    assert first not in [b["symbol"] for b in decide(u, {}, 75.0, day, avoid=[first])["buys"]]


def test_each_sell_rule(world):
    _, days, u, day = world; k = days.index(day)
    s = next(s for s in stocks.POOL if 40 < u[s]["rsi2"][k] < 80); c = u[s]["c"][k]
    sells = lambda px, bought: decide(u, {s: dict(bought=bought, qty=0.1, px=px)}, 0.0, day)["sells"]
    assert sells(c, days[k - 3]) == [] and sells(c / 1.035, days[k - 3]) == [] and sells(c / 1.045, days[k - 3]) == [s]      # the +4% line
    assert sells(c / 0.91, days[k - 3]) == [] and sells(c / 0.89, days[k - 3]) == [s]                                       # the -10% line
    assert sells(c, days[k - 18]) == [] and sells(c, days[k - 19]) == [s]
    hot = next(s for s in stocks.POOL if u[s]["rsi2"][k] > 90)
    assert decide(u, {hot: dict(bought=days[k - 1], qty=0.1, px=u[hot]["c"][k])}, 0.0, day)["sells"] == [hot]
    assert decide(u, {hot: dict(bought=days[k - 1], qty=0.1, px=1.0, hands_off=True)}, 0.0, day)["sells"] == []


def order(sym, side, qty, px, day, agent=True, state="filled"):
    return {"id": f"{sym}{side}{day}", "symbol": sym, "side": side, "state": state, "cumulative_quantity": str(qty), "average_price": str(px),
            "created_at": f"{day}T14:45:00Z", "last_transaction_at": f"{day}T14:45:01Z", "agent_initiated": agent}


def morning(world, tmp_path, orders=(), positions=(), cash=75.0, drop=0, quote_day=None, today=None, value=None):
    bars, days, _, day = world; today = today or days[days.index(day) + 1]; b = cut(bars, day)
    for s in stocks.POOL[:drop]:
        b[s] = b[s][:-1]
    p = tmp_path / "o.json"; p.write_text(json.dumps({"data": {"orders": list(orders)}}))
    pf = {"total_value": str(value or cash), "cash": str(cash), "buying_power": {"buying_power": str(cash)}}
    return plan(today, pf, list(positions), {"close": {"date": quote_day or day}}, read_orders([str(p)]), b, CFG), today


def test_morning_places_orders_only_when_data_is_fresh(world, tmp_path):
    out, today = morning(world, tmp_path)
    assert out["ok"] and out["buys"]
    for bad in (dict(quote_day=today), dict(quote_day="2025-10-01"), dict(drop=20), dict(orders=[order("AAPL", "buy", 0.1, 100, today)])):
        r, _ = morning(world, tmp_path, **bad)
        assert not r["ok"] and r["buys"] == r["sells"] == [] and "NO ORDERS" in r["notes"][0]


def test_owner_shares_and_odd_positions_are_left_alone(world, tmp_path):
    _, days, u, day = world; k = days.index(day); d0 = days[k - 19]; s, t = "AAPL", "MSFT"; pa, pb = u[s]["o"][k - 19], u[t]["o"][k - 19]
    pos = lambda sym, q, px: {"symbol": sym, "quantity": str(q), "average_buy_price": str(px)}
    out, _ = morning(world, tmp_path, [order(s, "buy", 0.1, pa, d0)], [pos(s, 0.1, pa), pos(t, 1, pb)], cash=0.0, value=80)
    assert out["sells"] == [s]                                                     # 20th day: time limit; the owner's MSFT is untouched
    out, _ = morning(world, tmp_path, [order(s, "buy", 0.1, pa, d0), order(s, "buy", 1, pa, d0 + "x"[:0], agent=False) | {"id": "own"}], [pos(s, 1.1, pa)], cash=0.0, value=80)
    assert out["sells"] == [] and "left alone" in " ".join(out["notes"])           # the owner added shares of the same stock by hand


def test_big_loss_stops_new_buys(world, tmp_path):
    _, days, _, day = world; k = days.index(day)
    o = [order("AAPL", "buy", 0.25, 100, days[k - 9]), order("AAPL", "sell", 0.25, 40, days[k - 5])]
    out, _ = morning(world, tmp_path, o, cash=60.0)
    assert out["ok"] and out["halted"] and out["buys"] == []


def test_paper_account_keeps_its_books(world):
    _, days, u, _ = world; st = simulate(u, days[340])
    assert st["trades"] and len(st["positions"]) <= 3
    worth = st["cash"] + sum(h["qty"] * h["last"] for h in st["positions"].values())
    assert abs(worth - st["equity"]) < 1e-6 and st["cash"] > -1e-6


def test_missing_file_means_no_orders(capsys):
    from trading.daily import main
    assert main(["--today", "2026-12-23"] + [x for k in ("portfolio", "positions", "quote", "orders", "bars") for x in ("--" + k, "/nope.json")]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["buys"] == out["sells"] == []


def glance(world, moves, late=0, spy_day=None, extra=(), positions=None, stale=0, over=False):
    """Run the look-only position check on the day after `day`, with prices moved by `moves` since the last close (cost = last close)."""
    bars, days, u, day = world; k = days.index(day); today = days[k + 1]; c = {s: u[s]["c"][k] for s in moves}; names = ["SPY", *moves]
    at = datetime.datetime.fromisoformat(f"{today}T19:41:00+00:00")
    quotes = [{"symbol": s, "quote": {"last_trade_price": str(c.get(s, 100) * (1 + moves.get(s, 0))), "venue_last_trade_time": f"{spy_day or today}T19:40:30.123456789Z"},
               "close": {"date": day}} for s in names]
    if over:                                                                                       # the official close is out: today's, at the moved price
        for x in quotes:
            x["close"] = {"date": today, "price": x["quote"]["last_trade_price"]}; x["quote"].update(previous_close_date=day, last_trade_price="1")
    orders = [dict(symbol=s, side="buy", qty=0.1, px=c[s], date=days[k - 2], ts=days[k - 2], day=days[k - 2], bot=True) for s in moves] + list(extra)
    held = [{"symbol": s, "quantity": "0.1", "average_buy_price": str(c[s])} for s in moves] if positions is None else positions
    pf = {"total_value": "75", "cash": "20", "buying_power": {"buying_power": "20"}}; b = {s: cut(bars, days[k - stale])[s] for s in names}
    return look(at + datetime.timedelta(minutes=late), today, pf, held, quotes, orders, b, CFG), today


def test_position_check_reports_and_never_trades(world):
    _, days, u, day = world; k = days.index(day); a, b, c = [s for s in stocks.POOL if 40 < u[s]["rsi2"][k] < 80][:3]
    out, today = glance(world, {a: 0.05, b: 0.0, c: -0.12}, extra=[dict(symbol="KO", side="sell", qty=0, px=0, date=day, ts="z", day=days[k + 1], bot=True)])
    line = {x.split(":")[0]: x for x in out["text"].split("\n")}
    assert set(out) == {"ok", "send", "text"} and out["ok"] and out["send"]                    # nothing in it could be read as an order
    assert "If it closes here, the bot sells it" in line[a] and ("sharp bounce" in line[a] or "target hit" in line[a]) and "stop hit" in line[c]
    assert "Sells after a close above" in line[b] and "day 4 of 20" in line[b] and "did not fill" in line["KO"]
    assert out["text"].startswith("Afternoon check, ") and " 2:41 PM C" in out["text"] and "Orders today: none." in out["text"]      # 19:41 UTC in October
    assert "The market has closed, so the bot sells it" in glance(world, {a: 0.05}, late=120)[0]["text"]
    early = glance(world, {a: 0.05, b: 0.0}, late=120, over=True)[0]["text"]                       # an early close, with the official price already out
    assert "up 5.0%" in early and "The market has closed, so the bot sells it" in early and f"{b}: ${u[b]['c'][k]:.2f}, " in early
    sold = dict(symbol="KO", side="sell", qty=1, px=9, date=days[k + 1], ts="z", day=days[k + 1], bot=True)
    noon = glance(world, {b: 0.0}, late=-180, extra=[sold])[0]["text"]
    assert noon.startswith("Midday check, ") and " 11:41 AM C" in noon and "Orders today: sold KO." in noon


def test_position_check_stays_quiet_or_says_why(world, capsys):
    _, days, u, day = world; s = stocks.POOL[0]
    assert glance(world, {s: 0.0}, spy_day=day)[0] == dict(ok=True, send=False, text="The market is closed today.")
    none = glance(world, {}, positions=[])[0]
    assert none["ok"] and none["send"] and "no open positions" in none["text"] and "Orders today: none." in none["text"]
    assert "no longer shows it" in glance(world, {s: 0.0}, positions=[])[0]["text"]
    with pytest.raises(ValueError):
        glance(world, {s: 0.0}, stale=1)                                                       # old daily prices
    with pytest.raises(ValueError):
        glance(world, {s: 0.0}, stale=1, over=True)
    from trading.check import main
    assert main(["--today", "2026-12-23"] + [x for k in ("portfolio", "positions", "quotes", "orders", "bars") for x in ("--" + k, "/nope.json")]) == 1
    out = json.loads(capsys.readouterr().out); assert not out["ok"] and out["send"] and "placed no orders" in out["text"]
