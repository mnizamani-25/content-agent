"""Live account review: closed trades, win rates, the automatic stop and the add-money rule.

Rebuilt every run from Robinhood's filled orders, so no state is stored.

  python3 -m trading.review --orders <get_equity_orders JSON> [--orders more.json]
                            --bars <historicals JSON> [--bars ...] --value <account value> [--today YYYY-MM-DD] [--weekly]

Automatic stop: if the strategy's P&L has fallen `halt_drawdown` (15%) from its peak, measured
against the money in the account, new buys stop (sells continue) until halt_reset_date in
config.json is set to a later date.

Add-money rule: over the last `lookback_days`, at least `min_closed_trades` closed trades, a win
rate of at least `min_win_rate`, a profit, and a drawdown under `max_drawdown`. It only suggests;
deposits are always made by the user.
"""
import argparse, datetime, json, os
from collections import defaultdict, deque

from trading.stocks import POOL, prepare, simulate

CONFIG = os.path.join(os.path.dirname(__file__), "config.json")
FILLED = {"filled", "partially_filled_rest_cancelled", "partially_filled"}


def read_orders(paths, since=""):
    """Every order created from `since`, oldest first. "bot" is False for orders the owner made by hand."""
    out, seen = [], set()
    for path in paths:
        raw = json.load(open(path))
        for o in raw.get("data", raw)["orders"]:
            if o["id"] in seen or o["created_at"][:10] < since:
                continue
            seen.add(o["id"])
            filled = o.get("state") in FILLED and o.get("average_price")
            ts = o.get("last_transaction_at") or o["created_at"]
            out.append(dict(symbol=o["symbol"], side=o["side"], qty=float(o.get("cumulative_quantity") or 0) if filled else 0.0,
                            px=float(o["average_price"]) if filled else 0.0, date=ts[:10], ts=ts, day=o["created_at"][:10],
                            bot=o.get("agent_initiated") is not False))
    return sorted(out, key=lambda o: o["ts"])


def match_trades(fills):
    """FIFO-match the bot's buys with any later sells per symbol. Returns closed trades and open lots."""
    lots, closed = defaultdict(deque), []
    for f in fills:
        if f["qty"] <= 0 or (f["side"] == "buy" and not f.get("bot", True)):
            continue
        if f["side"] == "buy":
            lots[f["symbol"]].append(dict(qty=f["qty"], px=f["px"], date=f["date"]))
            continue
        left = f["qty"]
        while left > 1e-9 and lots[f["symbol"]]:
            lot = lots[f["symbol"]][0]
            q = min(left, lot["qty"])
            closed.append(dict(symbol=f["symbol"], bought=lot["date"], sold=f["date"], qty=q, buy_px=lot["px"],
                               sell_px=f["px"], pnl=q * (f["px"] - lot["px"]), ret=f["px"] / lot["px"] - 1))
            lot["qty"] -= q; left -= q
            if lot["qty"] <= 1e-6:
                lots[f["symbol"]].popleft()
    return closed, {s: list(v) for s, v in lots.items() if v}


def window(closed, today, days):
    since = (datetime.date.fromisoformat(today) - datetime.timedelta(days=days)).isoformat()
    t = [x for x in closed if x["sold"] > since]
    wins = sum(1 for x in t if x["pnl"] > 0)
    return dict(days=days, trades=len(t), wins=wins, win_rate=wins / len(t) if t else None,
                pnl=sum(x["pnl"] for x in t))


def review(fills, last_close, value, today, cfg):
    fills = [f for f in fills if f["date"] >= cfg["live_start"]]
    closed, open_lots = match_trades(fills)
    unreal = sum(l["qty"] * (last_close.get(s, l["px"]) - l["px"]) for s, ls in open_lots.items() for l in ls)
    realized = sum(x["pnl"] for x in closed)
    pnl_now = realized + unreal
    base = value - pnl_now  # money put in, net of this strategy's gains and losses
    reset = cfg.get("halt_reset_date") or ""
    # peak of the P&L curve; after a reset, the curve restarts from its level on the reset date
    peak = sum(x["pnl"] for x in closed if x["sold"] < reset) if reset else 0.0
    run = 0.0
    for x in sorted(closed, key=lambda x: x["sold"]):
        run += x["pnl"]
        if x["sold"] >= reset:
            peak = max(peak, run)
    peak = max(peak, pnl_now)
    dd = (peak - pnl_now) / (base + peak) if base + peak > 0 else 0.0
    halted = dd >= cfg["halt_drawdown"]
    r = cfg["deposit_rule"]
    w = window(closed, today, r["lookback_days"])
    deposit = (not halted and w["trades"] >= r["min_closed_trades"] and w["win_rate"] >= r["min_win_rate"]
               and w["pnl"] > 0 and dd < r["max_drawdown"])
    return dict(today=today, value=value, money_in=base, realized=realized, unrealized=unreal, pnl=pnl_now,
                peak_pnl=peak, drawdown=dd, halted=halted, halt_at=cfg["halt_drawdown"],
                week=window(closed, today, 7), two_weeks=window(closed, today, 14),
                all_time=window(closed, today, 100000), closed=closed, open_lots=open_lots,
                suggest_deposit=r["suggest_amount"] if deposit else 0)


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def text(rv, paper=None):
    L = [f"Strategy review, {rv['today']}",
         f"Account ${rv['value']:.2f} | money in ${rv['money_in']:.2f} | P&L ${rv['pnl']:+.2f} "
         f"(realized ${rv['realized']:+.2f}, open ${rv['unrealized']:+.2f})",
         f"Drawdown from peak: {rv['drawdown'] * 100:.1f}% (automatic stop at {rv['halt_at'] * 100:.0f}%)"]
    if rv["halted"]:
        L.append("STOPPED: new buys are paused. Review the strategy before resetting halt_reset_date.")
    for k, lab in (("week", "Last 7 days"), ("two_weeks", "Last 14 days"), ("all_time", "Since start")):
        w = rv[k]
        L.append(f"{lab}: {w['trades']} closed trades, {w['wins']} won ({pct(w['win_rate'])}), ${w['pnl']:+.2f}")
    if rv["closed"]:
        L.append("Recent trades:")
        for x in rv["closed"][-5:]:
            L.append(f"  {x['symbol']} {x['bought']} -> {x['sold']}: {x['ret'] * 100:+.1f}% (${x['pnl']:+.2f})")
    if rv["open_lots"]:
        L.append("Holding: " + ", ".join(f"{s} since {ls[0]['date']}" for s, ls in rv["open_lots"].items()))
    if rv["suggest_deposit"]:
        L.append(f"ADD-MONEY RULE MET: the last 2 weeks went well. Consider depositing "
                 f"${rv['suggest_deposit']} (your choice, in the Robinhood app).")
    else:
        L.append("Add-money rule: not met this time.")
    if paper is not None:
        n = len(paper["trades"]); w = sum(x["ret"] > 0 for x in paper["trades"])
        L.append(f"Same rules on paper since start: ${paper['equity']:.2f} from $75, {n} trades, {w} won. "
                 "Live and paper should be close; a big gap means something is off.")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", action="append", required=True)
    ap.add_argument("--bars", action="append", required=True)
    ap.add_argument("--value", type=float, required=True, help="account total value now")
    ap.add_argument("--today", default=datetime.date.today().isoformat())
    ap.add_argument("--weekly", action="store_true", help="add the paper comparison and the age of the stock list")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    from trading.daily import read_bars
    cfg = json.load(open(CONFIG))
    bars = read_bars(a.bars)
    last_close = {s: rows[-1][4] for s, rows in bars.items() if rows}
    rv = review(read_orders(a.orders, cfg["live_start"]), last_close, a.value, a.today, cfg)
    paper = simulate(prepare({s: b for s, b in bars.items() if s in POOL or s == "SPY"}), cfg["live_start"]) if a.weekly else None
    if a.json:
        print(json.dumps(dict(rv, paper=paper), indent=1, default=float))
        return
    print(text(rv, paper))
    if a.weekly:
        made = json.load(open(os.path.join(os.path.dirname(__file__), "stock_pool.json")))["as_of"]
        age = (datetime.date.fromisoformat(a.today) - datetime.date.fromisoformat(made)).days
        print(f"Stock list made {made} ({age} days ago)." + (" It is time to refresh it: ask Claude to update the stock list." if age > 90 else ""))


if __name__ == "__main__":
    main()
