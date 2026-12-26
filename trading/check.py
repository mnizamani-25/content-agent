"""A look at every position while the market is open, with all times in US Central. It never trades. It prints each position's gain, its sell lines, and what the next
morning run would do if the day closed at the price right now. Selling during the day tested worse (research/stocks/README.md).

  python3 -m trading.check --today 2026-12-28 --portfolio p.json --positions pos.json --quotes q.json --orders o1.json [--orders ...] --bars b1.json [--bars ...]

--quotes and --bars cover SPY and every stock held (bars: daily, about 19 months; none needed when nothing is held).
Prints JSON: ok, send (false only when the market is closed all day) and text.
"""
import argparse, datetime, json, sys
from zoneinfo import ZoneInfo

from trading.daily import bot_holdings, read_bars, rows_of
from trading.review import CONFIG, match_trades, read_orders, review
from trading.stocks import RULES, decide, prepare

NY, CT = ZoneInfo("America/New_York"), ZoneInfo("America/Chicago")      # the exchange's day; the owner's clock


def when(ts):
    return datetime.datetime.fromisoformat(ts[:19] + "+00:00")      # cut the nanoseconds; Robinhood times are UTC


def look(now, today, portfolio, positions, quotes, orders, bars, cfg):
    q = {r["symbol"]: r for r in quotes}; spy = when(q["SPY"]["quote"]["venue_last_trade_time"])
    if spy.astimezone(NY).date().isoformat() != today:
        return dict(ok=True, send=False, text="The market is closed today.")
    shut = (now - spy).total_seconds() > 900                         # no SPY trade for 15 minutes: the market has closed (early)
    over = {s for s, r in q.items() if r["close"]["date"] == today}  # after an early close the official close can already be today's
    live = {s: float(r["close"]["price"] if s in over else r["quote"]["last_trade_price"]) for s, r in q.items()}
    before = {s: r["quote"].get("previous_close_date") if s in over else r["close"]["date"] for s, r in q.items()}      # the last full day before today
    held = [p["symbol"] for p in positions if float(p["quantity"]) > 0]
    fills = [o for o in orders if o["qty"] > 0]; lots = match_trades(fills)[1]; ours = [s for s in held if s in lots]
    old = [s for s in ours if s not in live or s not in bars or bars[s][-1][0] != before[s]]
    if old:
        raise ValueError("no current price or price history for " + ", ".join(old))
    u = prepare({s: b + [[today] + [live[s]] * 4 + [0.0]] for s, b in bars.items() if s in live})      # today's price so far stands in for the close
    mine, _, notes = bot_holdings(positions, lots, u)
    notes += [f"{s}: the bot bought it, but the account no longer shows it. Please check it" for s in lots if s not in held]
    notes += [f"{o['symbol']}: today's {o['side']} order did not fill" for o in orders if o["bot"] and o["day"] == today and o["qty"] <= 0]
    out = decide(u, mine, 0.0, today, halted=True)                   # the live sell rules; halted=True means it only looks at sales
    why = {n[5:].split(":")[0]: "sharp bounce" if "bounced" in n else n.split(": ", 1)[1] for n in out["notes"] if n.startswith("SELL ")}
    at = now.astimezone(CT); done = [f"{'bought' if o['side'] == 'buy' else 'sold'} {o['symbol']}" for o in fills if o["bot"] and o["day"] == today]
    L = [f"{'Midday' if at.hour < 13 else 'Afternoon'} check, {at:%b %-d, %-I:%M %p %Z}", f"Orders today: {', '.join(done) or 'none'}."]
    for s, h in mine.items():
        day = sum(1 for d in u[s]["d"] if h["bought"] <= d <= today); gain = live[s] / h["px"] - 1
        line = f"{s}: ${live[s]:.2f}, {'up' if gain >= 0 else 'down'} {abs(gain) * 100:.1f}% (day {day} of {RULES['maxhold']}). "
        if s in out["sells"]:
            line += f"{'The market has closed, so' if shut else 'If it closes here,'} the bot sells it the next trading morning at 8:41 ({why[s]})."
        elif not h.get("hands_off"):
            line += f"Sells after a close above ${h['px'] * (1 + RULES['take']):.2f} or below ${h['px'] * (1 - RULES['stop']):.2f}."
        L.append(line)
    rv = review(fills, live, float(portfolio["total_value"]), today, cfg)
    L += ([] if mine else ["The bot has no open positions."]) + notes + [f"Account ${float(portfolio['total_value']):.2f}, cash ${float(portfolio['cash']):.2f}."]
    if rv["halted"]:
        L.append(f"The automatic stop is on ({rv['drawdown'] * 100:.0f}% below the best point): no new buys.")
    L.append(("Each one can also sell after a sharp bounce or 20 trading days. " if mine else "") + "This check only looks, it placed no orders.")
    return dict(ok=True, send=True, text="\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("today", "portfolio", "positions", "quotes"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--orders", action="append", required=True)
    ap.add_argument("--bars", action="append", default=[])
    ap.add_argument("--now", help="UTC time, YYYY-MM-DDTHH:MM:SS (default: now)")
    a = ap.parse_args(argv); cfg = json.load(open(CONFIG))
    try:
        now = when(a.now) if a.now else datetime.datetime.now(datetime.timezone.utc)
        out = look(now, a.today, rows_of(a.portfolio, None), rows_of(a.positions, "positions"), rows_of(a.quotes, "results"),
                   read_orders(a.orders, cfg["live_start"]), read_bars(a.bars, a.today), cfg)
    except (OSError, KeyError, ValueError, TypeError, IndexError) as e:
        out = dict(ok=False, send=True, text=f"The position check could not run ({type(e).__name__}: {e}). This check placed no orders.")
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
