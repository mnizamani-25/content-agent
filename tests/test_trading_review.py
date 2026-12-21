import json

from trading.review import match_trades, read_orders, review

CFG = {"live_start": "2026-12-21", "halt_drawdown": 0.15, "halt_reset_date": None,
       "deposit_rule": {"lookback_days": 14, "min_closed_trades": 3, "min_win_rate": 0.6,
                        "max_drawdown": 0.05, "suggest_amount": 25}}


def order(sym, side, qty, px, day, state="filled", oid=None):
    return {"id": oid or f"{sym}-{side}-{day}", "symbol": sym, "side": side, "state": state,
            "cumulative_quantity": str(qty), "average_price": str(px),
            "created_at": f"{day}T14:45:00Z", "last_transaction_at": f"{day}T14:45:01Z"}


def fills(*orders, tmp_path):
    p = tmp_path / "orders.json"
    p.write_text(json.dumps({"data": {"orders": list(orders)}}))
    return read_orders([str(p)])


def test_fifo_and_ignores_cancelled(tmp_path):
    f = fills(order("XLK", "buy", 0.1, 200, "2026-12-22"), order("XLK", "sell", 0.1, 210, "2026-12-24"),
              order("XLF", "buy", 0, 50, "2026-12-22", state="cancelled"), tmp_path=tmp_path)
    closed, lots = match_trades(f)
    assert len(closed) == 1 and abs(closed[0]["pnl"] - 1.0) < 1e-9 and not lots


def test_three_wins_suggest_deposit(tmp_path):
    o = []
    for k, s in enumerate(["XLK", "XLF", "XLV"]):
        o += [order(s, "buy", 0.1, 100, f"2027-01-0{k + 4}"), order(s, "sell", 0.1, 103, f"2027-01-0{k + 6}")]
    rv = review(fills(*o, tmp_path=tmp_path), {}, value=75.9, today="2027-01-09", cfg=CFG)
    assert rv["two_weeks"]["trades"] == 3 and rv["suggest_deposit"] == 25 and not rv["halted"]


def test_big_loss_halts_and_reset_clears(tmp_path):
    f = fills(order("SMH", "buy", 0.1, 250, "2027-01-04"), order("SMH", "sell", 0.1, 120, "2027-01-08"),
              tmp_path=tmp_path)
    rv = review(f, {}, value=62.0, today="2027-01-09", cfg=CFG)
    assert rv["halted"] and rv["drawdown"] > 0.15 and rv["suggest_deposit"] == 0
    rv2 = review(f, {}, value=62.0, today="2027-01-09", cfg=dict(CFG, halt_reset_date="2027-01-09"))
    assert not rv2["halted"]


def test_open_position_loss_counts(tmp_path):
    f = fills(order("XLK", "buy", 0.25, 100, "2027-01-04"), tmp_path=tmp_path)
    rv = review(f, {"XLK": 40.0}, value=60.0, today="2027-01-09", cfg=CFG)
    assert rv["unrealized"] < 0 and rv["halted"]
