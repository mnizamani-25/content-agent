"""Stock trend-dip strategy: indicators, rules and a day-by-day simulator (research: trading/research/stocks).

Pool  the 100 most-traded stocks that day (60-day median dollar volume) from stock_pool.json.
Buy   when the price a month ago is above the price a year ago, ADX(14) > 20 and the 2-day RSI < 30. Best score first:
      12-month momentum, plus half weight on the dip (2-day RSI and 5-day fall), plus half weight on MACD being under its signal.
      At most 3 positions, each about a third of the account, smaller in stocks that move more than 2% a day.
Sell  when the 2-day RSI > 90, a close is 4% above or 10% below cost, or after 20 trading days.
Everything is decided on a day's close and traded the next morning.
"""
import json, os
import numpy as np

from trading.engine import rsi, sma

POOL = json.load(open(os.path.join(os.path.dirname(__file__), "stock_pool.json")))["symbols"]
RULES = dict(top=100, adx_min=20, rsi_in=30, rsi_out=90, take=0.04, stop=0.10, maxhold=20, maxpos=3, vol_target=0.02, vol_floor=0.4, slip=0.0005)
MAX_ORDER = 30.0   # hard cap on any single buy, whatever the account size
NEED = 253         # bars of history before a stock can be bought


def ema(x, n):
    a, r = 2 / (n + 1), np.empty(len(x)); r[0] = x[0]
    for i in range(1, len(x)):
        r[i] = a * x[i] + (1 - a) * r[i - 1]
    return r


def wilder(x, n):
    x = np.nan_to_num(x); r = np.empty(len(x)); r[0] = x[0]
    for i in range(1, len(x)):
        r[i] = r[i - 1] + (x[i] - r[i - 1]) / n
    return r


def lag(x, n):
    r = np.full(len(x), np.nan)
    if len(x) > n:
        r[n:] = x[:-n]
    return r


def adx(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = wilder(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), n)
    um, dm = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        p = wilder(np.where((um > dm) & (um > 0), um, 0), n) / tr
        m = wilder(np.where((dm > um) & (dm > 0), dm, 0), n) / tr
        return wilder(abs(p - m) / np.where(p + m > 0, p + m, 1), n) * 100


def prepare(bars):
    """bars: {symbol: [[date, open, high, low, close, volume], ...]} sorted by date."""
    u = {}
    for s, rows in bars.items():
        if len(rows) < 2:
            continue
        o, h, l, c, v = np.array([r[1:6] for r in rows], dtype=float).T
        x = dict(d=[r[0] for r in rows], o=o, c=c, rsi2=rsi(c, 2), adx=adx(h, l, c), mom=lag(c, 21) / lag(c, 252) - 1)
        r1 = np.r_[0.0, c[1:] / c[:-1] - 1]
        x["vol"] = np.sqrt(np.clip(sma(r1 ** 2, 20) - sma(r1, 20) ** 2, 1e-10, None))
        x["fall5"] = (c / lag(c, 5) - 1) / (x["vol"] * np.sqrt(5))
        m = ema(c, 12) - ema(c, 26); x["macd"] = (m - ema(m, 9)) / c
        x["dvol"] = np.full(len(c), np.nan)
        if len(c) >= 60:
            x["dvol"][59:] = np.median(np.lib.stride_tricks.sliding_window_view(c * v, 60), axis=1)
        x["idx"] = {d: i for i, d in enumerate(x["d"])}
        u[s] = x
    return u


def picks(u, day, p=RULES):
    """Stocks the screener passes on `day`'s close, best first: [(score, symbol, details)], and the pool size."""
    at = {s: x["idx"][day] for s, x in u.items() if s in POOLSET and day in x["idx"]}
    at = {s: i for s, i in at.items() if i >= NEED - 1 and not np.isnan(u[s]["dvol"][i])}
    pool = sorted(at, key=lambda s: (-u[s]["dvol"][at[s]], s))[:p["top"]]

    def rank(key, sign):
        order = sorted(pool, key=lambda s: sign * u[s][key][at[s]])
        return {s: k / max(len(pool) - 1, 1) for k, s in enumerate(order)}
    mom, r2, f5, md = rank("mom", 1), rank("rsi2", -1), rank("fall5", -1), rank("macd", -1)
    out = []
    for s in pool:
        x, i = u[s], at[s]
        if x["mom"][i] > 0 and x["rsi2"][i] < p["rsi_in"] and x["adx"][i] > p["adx_min"]:
            score = round(mom[s] + 0.5 * (r2[s] + f5[s]) / 2 + 0.5 * md[s], 5)
            out.append((score, s, dict(rsi2=float(x["rsi2"][i]), adx=float(x["adx"][i]), mom=float(x["mom"][i]), vol=float(x["vol"][i]))))
    return sorted(out, key=lambda z: (-z[0], z[1])), len(pool)


POOLSET = set(POOL)


def decide(u, holdings, buying_power, day, p=RULES, halted=False, avoid=(), max_order=MAX_ORDER, found=None, unsettled=0.0):
    """Orders for the morning after `day`'s close.

    holdings: {symbol: {"bought": "YYYY-MM-DD", "qty": float, "px": cost per share, "hands_off": bool}}, the bot's own only.
    buying_power: settled cash before today's sales (money from a sale is spendable the next day).
    avoid: symbols never to buy (for example shares the owner bought by hand).
    unsettled: sale money not spendable yet; it counts towards the size of a third of the account, not towards cash."""
    notes, sells, value = [], [], 0.0
    for s, h in holdings.items():
        x = u.get(s); i = x["idx"].get(day) if x else None
        if i is None:
            value += h["qty"] * h["px"]; notes.append(f"{s}: no price for {day}, left alone"); continue
        c = x["c"][i]; value += h["qty"] * c; gain = c / h["px"] - 1
        if h.get("hands_off"):
            continue
        held = sum(1 for d in x["d"] if h["bought"] <= d <= day)      # trading days, counting the buy day
        why = (f"2-day RSI {x['rsi2'][i]:.0f}, bounced" if x["rsi2"][i] > p["rsi_out"] else f"up {gain * 100:.1f}%, target hit" if gain > p["take"]
               else f"down {-gain * 100:.1f}%, stop hit" if gain < -p["stop"] else f"held {held} days, time limit" if held >= p["maxhold"] else None)
        if why:
            sells.append(s); notes.append(f"SELL {s}: {why}")
        else:
            notes.append(f"KEEP {s}: day {held} of {p['maxhold']}, {gain * 100:+.1f}%")
    equity, npos, cash, buys = buying_power + unsettled + value, len(holdings) - len(sells), buying_power, []
    if halted:
        return dict(as_of=day, sells=sells, buys=[], notes=notes + ["AUTOMATIC STOP is on (15% below the peak): no new buys"])
    found = picks(u, day, p)[0] if found is None else found
    if not found:
        notes.append("No stock passed the screener")
    for score, s, f in found:
        if npos >= p["maxpos"]:
            break
        if (s in holdings and s not in sells) or s in avoid:      # a stock sold today may be bought back if it still passes (as tested)
            continue
        want = equity / p["maxpos"] * min(1.0, max(p["vol_floor"], p["vol_target"] / f["vol"]))
        if max_order:
            want = min(want, max_order)
        amount = min(cash, want)
        if amount < want / 2 * 0.999 or (max_order and amount < 1):
            notes.append(f"{s}: passed, but only ${cash:.2f} of settled cash is free, so waiting"); break
        buys.append(dict(symbol=s, dollars=np.floor(amount * 100) / 100 if max_order else amount)); cash -= amount; npos += 1
        notes.append(f"BUY {s}: up {f['mom'] * 100:.0f}% in its yearly trend, 2-day RSI {f['rsi2']:.0f}, trend strength {f['adx']:.0f}")
    return dict(as_of=day, sells=sells, buys=buys, notes=notes)


def simulate(u, start, cash=75.0, p=RULES, max_order=MAX_ORDER, end="9999"):
    """Trade the rules on paper from `start`, using decide() exactly as the live bot does."""
    days, at = u["SPY"]["d"], u["SPY"]["idx"]
    pos, trades, due, slip, equity = {}, [], 0.0, p["slip"], cash
    span = [d for d in days[1:] if start <= d <= end]
    for d in span:
        cash += due; due = 0.0      # yesterday's sale money settles today
        plan = decide(u, pos, cash, days[at[d] - 1], p, max_order=max_order)
        for s in plan["sells"]:
            i = u[s]["idx"].get(d)
            if i is None:
                continue
            h = pos.pop(s); px = u[s]["o"][i] * (1 - slip); due += h["qty"] * px
            trades.append(dict(symbol=s, bought=h["bought"], sold=d, ret=px / h["px"] - 1))
        for b in plan["buys"]:
            i = u[b["symbol"]]["idx"].get(d)
            if i is None:
                continue
            px = u[b["symbol"]]["o"][i] * (1 + slip); pos[b["symbol"]] = dict(bought=d, qty=b["dollars"] / px, px=px); cash -= b["dollars"]
        equity = cash + due
        for s, h in pos.items():
            i = u[s]["idx"].get(d); h["last"] = u[s]["c"][i] if i is not None else h.get("last", h["px"]); equity += h["qty"] * h["last"]
    return dict(last_date=span[-1] if span else None, equity=equity, cash=cash + due, positions=pos, trades=trades)
