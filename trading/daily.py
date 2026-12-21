"""Daily paper-trading report for the ETF dip-buy strategy.

The paper account is rebuilt from scratch every run: it starts with $75 on --start and
trades the rules on real daily bars up to the latest one. Nothing is stored between runs.

  python -m trading.daily --bars <robinhood get_equity_historicals JSON> [--bars more.json]
"""
import argparse, json, sys

from trading.engine import UNIVERSE, decide, prepare, simulate

START = "2026-12-22"


def read_bars(paths):
    bars = {}
    for path in paths:
        raw = json.load(open(path))
        for r in raw.get("data", raw).get("results", []):
            rows = [[b["begins_at"][:10], float(b["open_price"]), float(b["high_price"]), float(b["low_price"]),
                     float(b["close_price"]), b.get("volume", 0)] for b in r["bars"] if not b.get("interpolated")]
            bars[r["symbol"]] = sorted(rows)
    return bars


def report(st, start, cash0=75.0):
    lines = [f"ETF dip-buy, PAPER account (started {start} with ${cash0:.0f})",
             f"As of {st['last_date']} close: ${st['equity']:.2f} ({(st['equity'] / cash0 - 1) * 100:+.1f}%)"]
    lines.append("Market filter (SPY above 50-day avg): " + ("ON, buys allowed" if st["market_ok"] else "OFF, no new buys"))
    if st["positions"]:
        lines.append("Holding:")
        for s, q in st["positions"].items():
            lines.append(f"  {s}: bought {q['d']} at ${q['px']:.2f}, day {q['n']} of 10")
    else:
        lines.append("Holding: nothing (all cash)")
    lines.append("Orders for the next open: " + (", ".join([f"SELL {s}" for s in st["next_sells"]] +
                                                          [f"BUY {s}" for s in st["next_buys"]]) or "none"))
    t = st["trades"]
    if t:
        wins = sum(1 for x in t if x["ret"] > 0)
        lines.append(f"Closed trades: {len(t)}, won {wins} ({wins / len(t) * 100:.0f}%)")
        for x in t[-3:]:
            lines.append(f"  {x['symbol']} {x['bought']} -> {x['sold']}: {x['ret'] * 100:+.1f}%")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", action="append", required=True)
    ap.add_argument("--start", default=START)
    ap.add_argument("--json", action="store_true", help="print machine-readable state instead of text")
    ap.add_argument("--live", metavar="HOLDINGS_JSON",
                    help='live mode: {"SYM": {"bought": "YYYY-MM-DD", "qty": 0.1}} of strategy ETFs held now')
    ap.add_argument("--buying-power", type=float, help="live mode: settled buying power in dollars")
    ap.add_argument("--halted", action="store_true", help="live mode: automatic stop is on, no new buys")
    a = ap.parse_args(argv)
    bars = read_bars(a.bars)
    missing = [s for s in UNIVERSE if s not in bars]
    if "SPY" in missing:
        sys.exit("SPY bars are required")
    u = prepare({s: b for s, b in bars.items() if s in UNIVERSE})
    if a.live:
        if a.buying_power is None:
            sys.exit("--buying-power is required with --live")
        holdings = {s: h for s, h in json.load(open(a.live)).items() if s in UNIVERSE}
        print(json.dumps(decide(u, holdings, a.buying_power, halted=a.halted), indent=1))
        return
    st = simulate(u, a.start)
    if a.json:
        st["positions"] = {s: {k: v for k, v in q.items()} for s, q in st["positions"].items()}
        print(json.dumps(st, default=float, indent=1))
    else:
        print(report(st, a.start))
        if missing:
            print("Missing data for: " + ", ".join(missing))


if __name__ == "__main__":
    main()
