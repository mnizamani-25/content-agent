"""Which Robinhood price alerts the bot's positions need, so the prices are watched all day between the bot's own runs.

Robinhood watches the prices and notifies the owner's phone. An alert never sells anything: the bot still decides on the day's close and
trades the next morning, because selling as soon as a line is touched tested worse (research/stocks/README.md).

  python3 -m trading.alerts --positions pos.json --orders o1.json [--orders ...] --alerts a1.json [--alerts ...]

The files are Robinhood's answers from get_equity_positions, get_equity_orders (since `live_start`) and get_alerts (every page).
Prints JSON: ok, create (alerts to make), pause (the bot's own alerts for positions it no longer has) and text.
Only an alert that sits exactly on a sell line of one of the bot's own buys counts as the bot's. The owner's alerts are never listed.
An alert that already exists is left as it is, also when it is switched off: the owner may have done that.
"""
import argparse, json, sys

from trading.daily import bot_holdings, rows_of
from trading.review import CONFIG, match_trades, read_orders
from trading.stocks import RULES


def lines(px):
    """The two sell lines for a cost price, in whole cents as in the position check."""
    return {("price_above", f"{px * (1 + RULES['take']):.2f}"), ("price_below", f"{px * (1 - RULES['stop']):.2f}")}


def plan_alerts(positions, orders, alerts):
    fills = [o for o in orders if o["qty"] > 0]
    mine, _, notes = bot_holdings(positions, match_trades(fills)[1], {})
    want = {(s, *x) for s, h in mine.items() if not h.get("hands_off") for x in lines(h["px"])}
    ours = want | {(o["symbol"], *x) for o in fills if o["bot"] and o["side"] == "buy" for px in (o["px"], round(o["px"], 2)) for x in lines(px)}      # Robinhood shows the cost in whole cents
    have, pause = set(), []
    for a in alerts:
        if a["condition_type"] not in ("price_above", "price_below"):
            continue
        key = (a["symbol"], a["condition_type"], f"{float(a['condition']['target_price']):.2f}"); have.add(key)
        if a["enabled"] and key in ours - want:
            pause.append(dict(alert_id=a["alert_id"], symbol=key[0], condition_type=key[1], threshold=key[2]))
    create = [dict(symbol=s, condition_type=c, threshold=t, asset_class="equity") for s, c, t in sorted(want - have)]
    say = lambda x: f"{x['symbol']} {x['condition_type'][6:]} ${x['threshold']}"
    text = [f"{name}: {', '.join(map(say, rows))}." for name, rows in (("New price alerts", create), ("Paused price alerts", pause)) if rows]
    return dict(ok=True, create=create, pause=pause, text="\n".join(text + notes) or "Price alerts are up to date.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True)
    for k in ("orders", "alerts"):
        ap.add_argument("--" + k, action="append", required=True)
    a = ap.parse_args(argv)
    try:
        out = plan_alerts(rows_of(a.positions, "positions"), read_orders(a.orders, json.load(open(CONFIG))["live_start"]),
                          [x for p in a.alerts for x in rows_of(p, "alerts")])
    except (OSError, KeyError, ValueError, TypeError) as e:
        out = dict(ok=False, create=[], pause=[], text=f"The price alerts could not be checked ({type(e).__name__}: {e}). Nothing was changed.")
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
