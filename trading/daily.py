"""The morning run of the stock strategy: reads saved Robinhood answers and prints today's orders as JSON.

  python3 -m trading.daily --today 2026-12-23 --portfolio p.json --positions pos.json --quote spy.json
                           --orders o1.json [--orders ...] --bars b1.json [--bars ...]

--orders is every stock order since live_start (config.json), not only the bot's. Nothing is stored between runs.
If anything looks wrong (old prices, missing stocks, orders already placed today) it prints "ok": false and no orders.
"""
import argparse, json, sys

from trading.review import CONFIG, match_trades, read_orders, review
from trading.stocks import MAX_ORDER, NEED, POOL, RULES, decide, picks, prepare


def rows_of(path, key):
    raw = json.load(open(path))
    raw = raw.get("data", raw)
    return raw[key] if key else raw


def read_bars(paths, before="9999"):
    bars = {}
    for path in paths:
        for r in rows_of(path, "results"):
            rows = [[b["begins_at"][:10]] + [float(b[k]) for k in ("open_price", "high_price", "low_price", "close_price")] + [float(b.get("volume") or 0)]
                    for b in r["bars"] if not b.get("interpolated")]
            bars[r["symbol"]] = sorted(x for x in rows if x[0] < before and min(x[1:5]) > 0)
    return bars


def bot_holdings(positions, lots, u):
    """Split what the account holds into the bot's own positions and everything else."""
    mine, others, notes = {}, [], []
    for q in positions:
        s, qty = q["symbol"], float(q["quantity"])
        if qty <= 0:
            continue
        if s not in lots:
            others.append(s); continue
        n = sum(x["qty"] for x in lots[s]); cost = sum(x["qty"] * x["px"] for x in lots[s])
        px = float(q.get("average_buy_price") or cost / n); h = dict(bought=lots[s][0]["date"], qty=qty, px=px)
        same_cost = abs(qty * px / cost - 1) < 0.03      # still true after a stock split
        x = u.get(s); i = x["idx"].get(h["bought"]) if x else None
        if not same_cost:
            h["hands_off"] = True; notes.append(f"{s}: shares held don't match the bot's own orders, left alone. Please check it")
        elif x and i is not None and not 0.7 < px / x["o"][i] < 1.4:
            h["hands_off"] = True; notes.append(f"{s}: cost and price history don't fit (possible stock split), left alone. Please check it")
        mine[s] = h
    return mine, others, notes


def plan(today, portfolio, positions, quote, orders, bars, cfg):
    problems = []
    u, day = prepare(bars), quote["close"]["date"]
    have = [s for s in POOL if s in u and u[s]["d"][-1] == day]
    if day >= today:
        problems.append(f"the last closing price is dated {day}, which is not before today")
    if "SPY" not in u or u["SPY"]["d"][-1] != day:
        problems.append(f"SPY has no daily price for {day} yet")
    if len(have) < 0.95 * len(POOL):
        problems.append(f"only {len(have)} of {len(POOL)} stocks have a price for {day}")
    if sum(len(u[s]["d"]) >= NEED + 60 for s in have) < RULES["top"]:
        problems.append("too little price history was loaded")
    if any(o["day"] == today and o["bot"] for o in orders):
        problems.append("the bot already has orders from today")
    if problems:
        return dict(ok=False, today=today, sells=[], buys=[], notes=["NO ORDERS: " + "; ".join(problems)])
    value, cash = float(portfolio["total_value"]), float(portfolio["cash"])
    ready = min(float(portfolio["buying_power"]["buying_power"]), cash)
    fills = [o for o in orders if o["qty"] > 0]
    rv = review(fills, {s: x["c"][-1] for s, x in u.items()}, value, today, cfg)
    mine, others, notes = bot_holdings(positions, match_trades(fills)[1], u)
    found, pool = picks(u, day)
    out = decide(u, mine, ready, day, halted=rv["halted"], avoid=others, found=found, unsettled=cash - ready)
    return dict(ok=True, today=today, **{**out, "notes": notes + out["notes"]}, halted=rv["halted"], drawdown=round(rv["drawdown"], 4), pool=pool,
                passed=[f"{s} {score:.2f}" for score, s, _ in found][:10], max_order=MAX_ORDER)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("today", "portfolio", "positions", "quote"):
        ap.add_argument("--" + k, required=True)
    for k in ("orders", "bars"):
        ap.add_argument("--" + k, action="append", required=True)
    a = ap.parse_args(argv)
    cfg = json.load(open(CONFIG))
    try:
        out = plan(a.today, rows_of(a.portfolio, None), rows_of(a.positions, "positions"), rows_of(a.quote, "results")[0],
                   read_orders(a.orders, cfg["live_start"]), read_bars(a.bars, a.today), cfg)
    except (OSError, KeyError, ValueError, TypeError, IndexError) as e:
        out = dict(ok=False, today=a.today, sells=[], buys=[], notes=[f"NO ORDERS: an input file is missing or unreadable ({type(e).__name__}: {e})"])
    print(json.dumps(out, indent=1, default=float))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
