"""Crypto decisions for an Alpaca PRACTICE (paper) account. Prints orders; never sends any. Run it with `python3 -m trading.crypto.run`.

Two rules, told apart by the start of each order's client_order_id:
  main  the tested rule (research/crypto): daily dips in coins above their 100-day average while Bitcoin is above its own.
  quick practice trades on hourly dips, only there to exercise the machinery. The backtest says this kind of trading LOSES money, so
        it is refused on anything but a practice account.
Real money is refused altogether until the owner has approved it and LIVE_OK is changed.
"""
from datetime import datetime, timedelta, timezone

import numpy as np

COINS = "BTC ETH SOL XRP DOGE LTC LINK AVAX BCH UNI AAVE DOT SHIB PEPE CRV SUSHI YFI BAT GRT XTZ".split()
LIVE_OK = False
QUICK_COINS = COINS[:5] + ["LINK"]      # Alpaca answers with at most ~170 hourly bars at a time
TRIAL_END = datetime(2026, 12, 31, 0, 5, tzinfo=timezone.utc)      # Dec 30, 6:05 PM Central: quick trades stop and are sold
FEE = .0025
MAIN = dict(low=10, high=60, take=.08, stop=.20, hold=timedelta(days=15), slots=3, dollars=33, trend=100, bar=timedelta(days=1))
QUICK = dict(low=15, high=60, take=.015, stop=.03, hold=timedelta(hours=12), slots=3, dollars=15, trend=0, bar=timedelta(hours=1))
RULES = dict(main=MAIN, quick=QUICK)


def when(s):
    return datetime.fromisoformat(s[:19]).replace(tzinfo=timezone.utc)


def coin(symbol):
    s = symbol.replace("/", "")
    return s[:-3] if s.endswith("USD") else s


def read_bars(files, step, now):
    """Closing prices of finished bars, oldest first, by coin."""
    out = {}
    for f in files:
        for sym, rows in f["bars"].items():
            out.setdefault(coin(sym), {}).update({when(b["t"]): float(b["c"]) for b in rows if when(b["t"]) + step <= now})
    return {c: sorted(v.items()) for c, v in out.items()}


def rsi(c, n=3):
    d = np.diff(c); u = w = None
    for x in d:
        a, b = max(x, 0), max(-x, 0)
        u, w = (a, b) if u is None else (u + (a - u) / n, w + (b - w) / n)
    return 100 * u / max(u + w, 1e-12)


def holdings(orders, positions):
    """Open bot positions by coin. Quantity is what the account really holds, because Alpaca takes its fee in coins."""
    held, busy, real = {}, set(), {coin(p["symbol"]): p["qty"] for p in positions if float(p["qty"]) > 0}
    for o in sorted(orders, key=lambda o: o.get("filled_at") or o["submitted_at"]):
        rule, c = o["client_order_id"].split("-")[0], coin(o["symbol"])
        if rule not in RULES:
            continue
        if o["status"] in ("new", "accepted", "pending_new", "partially_filled"):
            busy.add(c)
        if not float(o.get("filled_qty") or 0):
            continue
        if o["side"] == "buy":
            held[c] = dict(rule=rule, px=float(o["filled_avg_price"]), at=when(o["filled_at"]))
        else:
            held.pop(c, None)
    notes = [f"{c}: the bot's buy is there but the account no longer holds it, so it is skipped." for c in held if not real.get(c)]
    return {c: dict(h, qty=real[c]) for c, h in held.items() if real.get(c)}, busy, notes, set(real)


def plan(account, daily, hourly, positions, orders, now, paper):
    if not paper and not LIVE_OK:
        return dict(ok=False, sells=[], buys=[], text="This is a real-money account. The crypto bot is only allowed on a practice account.")
    bars = dict(main=read_bars(daily, MAIN["bar"], now), quick=read_bars(hourly, QUICK["bar"], now))
    held, busy, notes, real = holdings(orders, positions); sells, buys = [], []; cash = float(account["cash"])
    if not bars["main"].get("BTC") or len(bars["main"]["BTC"]) < 100:
        return dict(ok=False, sells=[], buys=[], text="Not enough Bitcoin history to decide, so nothing is traded.")
    fresh = lambda b, r: bool(b) and now - b[-1][0] <= 2 * r["bar"] + timedelta(hours=2)
    for c, h in held.items():
        r, b = RULES[h["rule"]], bars[h["rule"]].get(c, [])
        if c in busy:
            continue
        after = [x for x in b if x[0] + r["bar"] > h["at"]]      # only bars that closed after the buy
        why = "the trial is over" if h["rule"] == "quick" and now >= TRIAL_END else "held long enough" if now - h["at"] >= r["hold"] else None
        if after and fresh(b, r):
            g = b[-1][1] / h["px"] - 1
            why = "took profit" if g > r["take"] else "stopped the loss" if g < -r["stop"] else "bounced" if len(b) > 10 and rsi([x[1] for x in b]) > r["high"] else why
        elif not fresh(b, r):
            notes.append(f"{c}: no recent price.")
        if why:
            sells.append(dict(symbol=c + "/USD", qty=h["qty"], rule=h["rule"], why=why, client_order_id=f"{h['rule']}-{now:%Y%m%d%H}-{c}-sell"))
    btc = [x[1] for x in bars["main"]["BTC"]]; avg = float(np.mean(btc[-100:])); up = btc[-1] > avg and fresh(bars["main"]["BTC"], MAIN)
    bought = {(o["client_order_id"].split("-")[0], coin(o["symbol"]), when(o["submitted_at"])) for o in orders if o["side"] == "buy"}
    for name, r in RULES.items():
        if (name == "main" and not up) or (name == "quick" and (not paper or now >= TRIAL_END)):
            continue
        free = r["slots"] - sum(h["rule"] == name for h in held.values()); found = []
        for c in COINS if name == "main" else QUICK_COINS:
            b = bars[name].get(c, []); p = [x[1] for x in b]
            if not fresh(b, r) or len(p) < max(r["trend"], 20) or c in real or c in busy or any(x["symbol"] == c + "/USD" for x in buys):
                continue
            if any(n == name and k == c and t >= b[-1][0] + r["bar"] for n, k, t in bought):       # one buy per finished bar
                continue
            if rsi(p) < r["low"] and (not r["trend"] or p[-1] > np.mean(p[-r["trend"]:])):
                found.append((rsi(p), c))
        for x, c in sorted(found)[:max(free, 0)]:
            if cash >= r["dollars"]:
                cash -= r["dollars"]; buys.append(dict(symbol=c + "/USD", notional=r["dollars"], rule=name, client_order_id=f"{name}-{now:%Y%m%d%H}-{c}-buy"))
    text = [f"Bitcoin closed its last full day at ${btc[-1]:,.0f}, {'above' if up else 'below'} its 100-day average (${avg:,.0f}), so the main strategy {'may buy' if up else 'is waiting'}."]
    text += [f"Sell {s['symbol'][:-4]} ({s['rule']}): {s['why']}." for s in sells] + [f"Buy ${b['notional']} of {b['symbol'][:-4]} ({b['rule']})." for b in buys]
    return dict(ok=True, sells=sells, buys=buys, holding={c: h["rule"] for c, h in held.items()}, text="\n".join(text + notes))



def score(orders):
    """Finished trades by rule with the result in dollars after the fee (0.25% each way; on buys Alpaca already took it in coins)."""
    open_, done = {}, []
    for o in sorted((o for o in orders if float(o.get("filled_qty") or 0)), key=lambda o: o["filled_at"]):
        rule, c, d = o["client_order_id"].split("-")[0], coin(o["symbol"]), float(o["filled_qty"]) * float(o["filled_avg_price"])
        if rule in RULES and o["side"] == "buy":
            open_[c] = (rule, d)
        elif rule in RULES and c in open_:
            r, cost = open_.pop(c); done.append((r, c, d * (1 - FEE) - cost))
    return done
