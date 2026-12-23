"""ETF dip-buy strategy: indicators, rules and a day-by-day simulator.

RETIRED on 2026-12-23: the live bot now runs trading/stocks.py. Kept for the older research and its rsi/sma helpers.

Rules (chosen in trading/research, 2022-2026 backtests):
  Buy  an ETF when its 2-day RSI < 10, it closes above its 50- and 200-day averages,
       and SPY closes above its own 50-day average. Fill at the next open.
  Sell when the 2-day RSI > 70, or after 10 trading days. Fill at the next open.
  Hold at most 3 positions, each about a third of the account.
"""
import numpy as np

UNIVERSE = ["SPY", "QQQ", "IWM", "IJR", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB",
            "XLRE", "XLC", "SMH", "GLD", "SLV", "TLT", "IEF", "HYG", "EEM", "EFA", "IBIT", "ARKK", "KRE", "XBI",
            "XHB", "ITB", "USO"]

RULES = dict(rsi_in=10, rsi_out=70, maxhold=10, maxpos=3, slip=0.0005, regime=[("SPY", 50, "above")])


def sma(x, n):
    r = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.cumsum(np.insert(x, 0, 0))
        r[n - 1:] = (cs[n:] - cs[:-n]) / n
    return r


def rsi(c, n):
    r = np.full(len(c), np.nan)
    if len(c) <= n + 1:
        return r
    d = np.diff(c, prepend=c[0])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = up[1:n + 1].mean(), dn[1:n + 1].mean()
    for i in range(n, len(c)):
        if i > n:
            au = (au * (n - 1) + up[i]) / n
            ad = (ad * (n - 1) + dn[i]) / n
        r[i] = 100.0 if ad == 0 else 100 - 100 / (1 + au / ad)
    return r


def prepare(bars):
    """bars: {symbol: [[date, open, high, low, close, volume], ...]} sorted by date."""
    u = {}
    for s, rows in bars.items():
        if not rows:
            continue
        a = np.array([r[1:5] for r in rows], dtype=float)
        x = dict(d=[r[0] for r in rows], o=a[:, 0], h=a[:, 1], l=a[:, 2], c=a[:, 3])
        x["sma50"], x["sma200"], x["rsi2"] = sma(x["c"], 50), sma(x["c"], 200), rsi(x["c"], 2)
        x["idx"] = {d: i for i, d in enumerate(x["d"])}
        u[s] = x
    return u


def regime_ok(u, d, rules):
    for sym, n, side in rules:
        x = u.get(sym)
        i = x["idx"].get(d) if x else None
        if i is None or np.isnan(x[f"sma{n}"][i]):
            return False
        if (x["c"][i] > x[f"sma{n}"][i]) != (side == "above"):
            return False
    return True


def entry_score(x, i, p):
    c = x["c"][i]
    if i < 200 or np.isnan(x["sma200"][i]) or not (c > x["sma200"][i] and c > x["sma50"][i]):
        return None
    return -x["rsi2"][i] if x["rsi2"][i] < p["rsi_in"] else None


MAX_ORDER = 30.0  # hard cap on any single buy, whatever the account size


def decide(u, holdings, buying_power, p=RULES, halted=False):
    """Live orders for the next open from the latest completed bars.

    holdings: {symbol: {"bought": "YYYY-MM-DD", "qty": float}} for this strategy's ETFs only.
    buying_power: settled cash available now (cash account: unsettled sale money is excluded).
    Returns {"sells": [...], "buys": [{"symbol", "dollars"}], "notes": [...]}."""
    spy = u["SPY"]
    last = spy["d"][-1]
    notes, sells = [], []
    value = 0.0
    for s, h in holdings.items():
        x = u.get(s)
        if x is None or x["d"][-1] != last:
            notes.append(f"{s}: no bar for {last}, left alone")
            continue
        i = len(x["d"]) - 1
        value += h["qty"] * x["c"][i]
        held = sum(1 for d in x["d"] if d >= h["bought"])  # trading days incl. the buy day
        if x["rsi2"][i] > p["rsi_out"]:
            sells.append(s); notes.append(f"{s}: 2-day RSI {x['rsi2'][i]:.0f} > {p['rsi_out']}, sell")
        elif held >= p["maxhold"]:
            sells.append(s); notes.append(f"{s}: held {held} days, time limit, sell")
    equity = buying_power + value
    slots = p["maxpos"] - (len(holdings) - len(sells))
    buys = []
    if halted:
        notes.append("AUTOMATIC STOP is on (account fell 15% from its peak): no new buys")
    elif not regime_ok(u, last, p["regime"]):
        notes.append("SPY below its 50-day average: no new buys")
    else:
        cands = []
        for s, x in u.items():
            if s in holdings or s not in UNIVERSE or x["d"][-1] != last:
                continue
            v = entry_score(x, len(x["d"]) - 1, p)
            if v is not None:
                cands.append((v, s))
        cash = buying_power
        for _, s in sorted(cands, reverse=True)[:max(0, slots)]:
            dollars = round(min(cash, equity / p["maxpos"], MAX_ORDER), 2)
            if dollars < 1:
                notes.append(f"{s}: signal, but only ${cash:.2f} settled cash, skipped")
                continue
            buys.append(dict(symbol=s, dollars=dollars)); cash -= dollars
            notes.append(f"{s}: 2-day RSI {u[s]['rsi2'][-1]:.1f} in an uptrend, buy ${dollars:.2f}")
    return dict(as_of=last, sells=sells, buys=buys, notes=notes)


def simulate(u, start, cash=75.0, p=RULES):
    """Trade the rules day by day from `start` to the last bar. Returns the final state:
    cash, open positions, closed trades, and the orders queued for the next open."""
    dates = sorted({d for x in u.values() for d in x["d"] if d >= start})
    pos, trades, buys, sells, slip = {}, [], [], set(), p["slip"]
    for d in dates:
        for s in sorted(sells):
            i = u[s]["idx"].get(d)
            if i is None or s not in pos:
                continue
            q = pos.pop(s)
            px = u[s]["o"][i] * (1 - slip)
            cash += q["sh"] * px
            trades.append(dict(symbol=s, bought=q["d"], sold=d, buy_px=q["px"], sell_px=px, ret=px / q["px"] - 1))
            sells.discard(s)
        for s in [s for s in buys if s not in pos][:max(0, p["maxpos"] - len(pos))]:
            i = u[s]["idx"].get(d)
            if i is None:
                continue
            equity = cash + sum(q["sh"] * u[t]["c"][q["i"]] for t, q in pos.items())
            alloc = min(cash, equity / p["maxpos"])
            if alloc < 1:
                continue
            px = u[s]["o"][i] * (1 + slip)
            pos[s] = dict(sh=alloc / px, px=px, d=d, i=i, n=0)
            cash -= alloc
        buys = []
        for s, q in pos.items():
            i = u[s]["idx"].get(d)
            if i is None:
                continue
            q["n"] += 1
            q["i"] = i
            if u[s]["rsi2"][i] > p["rsi_out"] or q["n"] >= p["maxhold"]:
                sells.add(s)
        if regime_ok(u, d, p["regime"]):
            cands = []
            for s, x in u.items():
                i = x["idx"].get(d)
                if s in pos or i is None or s not in UNIVERSE:
                    continue
                v = entry_score(x, i, p)
                if v is not None:
                    cands.append((v, s))
            buys = [s for _, s in sorted(cands, reverse=True)]
    last = dates[-1] if dates else None
    equity = cash + sum(q["sh"] * u[s]["c"][q["i"]] for s, q in pos.items())
    free = p["maxpos"] - len(pos) + len(sells)
    return dict(last_date=last, cash=cash, equity=equity, positions=pos, trades=trades,
                next_sells=sorted(sells), next_buys=[s for s in buys if s not in pos][:max(0, free)],
                market_ok=regime_ok(u, last, p["regime"]) if last else False)
