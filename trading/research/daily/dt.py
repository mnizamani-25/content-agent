"""Daily-trading study: fast portfolio simulator and indicators (2008-2026 daily bars).

Signals are computed on a day's close and filled at the NEXT open with slippage, like the live bot
(one run a day, so stops and targets are checked on closes only, never intraday).
Cash account: money from a sale is spendable the next trading day (T+1 settlement)."""
import json, os
import numpy as np
from numba import njit

DATA = os.environ.get('LONG_BARS', '/tmp/claude-0/s/472803025735/scratchpad/bt/long/long.json')
BASE = ["SPY", "QQQ", "IWM", "IJR", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
        "SMH", "GLD", "SLV", "TLT", "IEF", "HYG", "EEM", "EFA", "IBIT", "ARKK", "KRE", "XBI", "XHB", "ITB", "USO"]
INV = ["SH", "PSQ", "RWM", "DOG"]
SAFE = ["UUP", "LQD", "TIP", "SHY"]
NONEQ = ["GLD", "SLV", "TLT", "IEF", "HYG", "IBIT", "USO"]
EQ = [s for s in BASE if s not in NONEQ]
NOCOM = [s for s in BASE if s not in ('USO', 'SLV')]     # no oil or silver
# Typical yearly dividend yields (recovered from Robinhood's adjusted feed; bond funds set to long-run levels).
# Added to account value only: wins and losses are judged on price alone.
YIELD = dict(SPY=.017, QQQ=.007, IWM=.013, IJR=.015, DIA=.018, XLK=.011, XLF=.019, XLE=.037, XLV=.016, XLI=.017, XLY=.010, XLP=.026, XLU=.030,
             XLB=.019, XLRE=.034, XLC=.0096, SMH=.009, TLT=.027, IEF=.022, HYG=.055, EEM=.022, EFA=.029, KRE=.024, XBI=.002, XHB=.008, ITB=.007,
             LQD=.035, TIP=.020, SHY=.015, UUP=.005)


def sma(x, n):
    r = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.cumsum(np.insert(x, 0, 0.0)); r[n - 1:] = (cs[n:] - cs[:-n]) / n
    return r


def rsi(c, n):
    r = np.full(len(c), np.nan)
    if len(c) <= n + 1:
        return r
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = up[1:n + 1].mean(), dn[1:n + 1].mean()
    for i in range(n, len(c)):
        if i > n:
            au = (au * (n - 1) + up[i]) / n; ad = (ad * (n - 1) + dn[i]) / n
        r[i] = 100.0 if ad == 0 else 100 - 100 / (1 + au / ad)
    return r


def load():
    raw = json.load(open(DATA))
    for r in raw['PSQ']:                      # 1-for-4 reverse split on 2014-11-06 missing from the feed
        if r[0] < '2014-11-06':
            r[1:5] = [v * 4 for v in r[1:5]]
    raw['EEM'] = [r for r in raw['EEM'] if r[0] >= '2008-01-18']   # wrong price scale before this
    dates = [r[0] for r in raw['SPY']]; ix = {d: i for i, d in enumerate(dates)}
    syms = BASE + INV + SAFE
    T, S = len(dates), len(syms)
    M = {k: np.full((T, S), np.nan) for k in ('o', 'h', 'l', 'c', 'sma5', 'sma10', 'sma20', 'sma50', 'sma100', 'sma200', 'rsi2', 'rsi3', 'rsi4',
                                              'ibs', 'vol20', 'dd3', 'crsi', 'z20', 'n', 'ret1', 'dn')}
    for j, s in enumerate(syms):
        rows = [r for r in raw[s] if r[0] in ix]
        t = np.array([ix[r[0]] for r in rows]); a = np.array([r[1:5] for r in rows], float)
        o, h, l, c = a.T
        for k, v in zip('ohlc', (o, h, l, c)):
            M[k][t, j] = v
        for n in (5, 10, 20, 50, 100, 200):
            M[f'sma{n}'][t, j] = sma(c, n)
        r2 = rsi(c, 2); M['rsi2'][t, j] = r2; M['rsi3'][t, j] = rsi(c, 3); M['rsi4'][t, j] = rsi(c, 4)
        M['crsi'][t, j] = r2 + np.r_[np.nan, r2[:-1]]
        M['ibs'][t, j] = np.where(h > l, (c - l) / np.where(h > l, h - l, 1), 0.5)
        lr = np.r_[np.nan, c[1:] / c[:-1] - 1]; M['ret1'][t, j] = lr
        v = np.full(len(c), np.nan); lr0 = np.nan_to_num(lr); m1, m2 = sma(lr0, 20), sma(lr0 ** 2, 20)
        v = np.sqrt(np.clip(m2 - m1 ** 2, 1e-10, None)); M['vol20'][t, j] = v
        M['dd3'][t, j] = np.r_[[np.nan] * 3, c[3:] / c[:-3] - 1] / (v * np.sqrt(3))   # 3-day drop in volatility units
        s20 = sma(c, 20); sd = np.sqrt(np.clip(sma(c ** 2, 20) - s20 ** 2, 1e-12, None)); M['z20'][t, j] = (c - s20) / sd
        dn = np.zeros(len(c))
        for i in range(1, len(c)):
            dn[i] = dn[i - 1] + 1 if c[i] < c[i - 1] else 0
        M['dn'][t, j] = dn; M['n'][t, j] = np.arange(len(c))
    return dates, syms, M


@njit(cache=True)
def sim(O, C, score, exitsig, size, t0, t1, maxpos, maxhold, take, stop, slip, settle, minfrac, yld):
    """score[t,s]: NaN = no signal, otherwise higher is bought first. exitsig[t,s]: sell at next open.
    take: sell at next open once the close is this far above the buy price (NaN = off). stop: same, below.
    size[t,s]: fraction of a normal slot. Returns daily equity, trade rows, and per-day counts."""
    S = O.shape[1]
    cash, uns = 1.0, 0.0
    sh = np.zeros(S); px = np.zeros(S); held = np.zeros(S, np.int64); bt = np.zeros(S, np.int64); last = np.zeros(S)
    sell = np.zeros(S, np.bool_)
    eq = np.zeros(t1 - t0 + 1); act = np.zeros(t1 - t0 + 1, np.int64); buysn = np.zeros(t1 - t0 + 1, np.int64)
    tr = np.zeros((40000, 6)); nt = 0
    for t in range(t0, t1 + 1):
        if settle:
            cash += uns; uns = 0.0
        val = 0.0; npos = 0
        for s in range(S):
            if sh[s] > 0:
                val += sh[s] * last[s]; npos += 1
        eqo = cash + uns + val
        for s in range(S):
            if sh[s] > 0 and sell[s] and not np.isnan(O[t, s]):
                p = O[t, s] * (1 - slip); got = sh[s] * p
                if settle: uns += got
                else: cash += got
                tr[nt, 0] = s; tr[nt, 1] = bt[s]; tr[nt, 2] = t; tr[nt, 3] = p / px[s] - 1; tr[nt, 4] = held[s]; tr[nt, 5] = sh[s] * px[s] / eqo; nt += 1
                sh[s] = 0; sell[s] = False; npos -= 1; act[t - t0] += 1
        if t > t0:                         # orders come from yesterday's close
            done = np.zeros(S, np.bool_)
            while npos < maxpos:
                best = -1; bv = -1e18
                for s in range(S):
                    v = score[t - 1, s]
                    if not done[s] and sh[s] == 0 and not np.isnan(v) and v > bv and not np.isnan(O[t, s]):
                        bv = v; best = s
                if best < 0:
                    break
                done[best] = True
                a = min(cash, eqo / maxpos * size[t - 1, best])
                if a < minfrac * size[t - 1, best] * eqo * 0.999:   # not enough settled cash for a worthwhile buy
                    break
                px[best] = O[t, best] * (1 + slip); sh[best] = a / px[best]; cash -= a; bt[best] = t; held[best] = 0
                last[best] = O[t, best]; npos += 1; act[t - t0] += 1; buysn[t - t0] += 1
        val = 0.0
        for s in range(S):
            if sh[s] > 0:
                held[s] += 1
                if not np.isnan(C[t, s]):
                    last[s] = C[t, s]
                    g = C[t, s] / px[s] - 1
                    if exitsig[t, s] or held[s] >= maxhold or (not np.isnan(take) and g > take) or (not np.isnan(stop) and g < -stop):
                        sell[s] = True
                val += sh[s] * last[s]; cash += sh[s] * last[s] * yld[s]
        eq[t - t0] = cash + uns + val
    return eq, tr[:nt], act, buysn


def stats(eq, tr, act, buysn, score, t0, t1, dates):
    r = tr[:, 3]; w = r > 0
    yrs = (t1 - t0 + 1) / 252
    dr = np.diff(eq, prepend=1.0) / np.r_[1.0, eq[:-1]]
    cand = (~np.isnan(score[t0:t1 + 1])).any(1)
    gl = -(r[~w]).sum()
    y = np.array([d[:4] for d in dates[t0:t1 + 1]]); yr = {}
    prev = 1.0
    for k in np.unique(y):
        e = eq[y == k][-1]; yr[k] = e / prev - 1; prev = e
    return dict(n=len(r), win=w.mean() if len(r) else 0, avg=r.mean() if len(r) else 0, aw=r[w].mean() if w.any() else 0,
                al=r[~w].mean() if (~w).any() else 0, worst=r.min() if len(r) else 0, pf=r[w].sum() / gl if gl > 0 else 9.9,
                ret=eq[-1] - 1, cagr=eq[-1] ** (1 / yrs) - 1, dd=(eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min(),
                sharpe=dr.mean() / dr.std() * np.sqrt(252) if dr.std() > 0 else 0, tpy=len(r) / yrs, cand=cand.mean(),
                actday=(act > 0).mean(), hold=tr[:, 4].mean() if len(r) else 0, yr=yr)


def fmt(m):
    return (f"win {m['win']*100:4.1f}% | {m['tpy']:4.0f} trades/yr | avg {m['avg']*100:+.2f}% (win {m['aw']*100:+.2f} / loss {m['al']*100:+.2f}, worst {m['worst']*100:.0f}) "
            f"| PF {m['pf']:.2f} | {m['cagr']*100:+5.1f}%/yr | maxDD {m['dd']*100:4.0f}% | Sharpe {m['sharpe']:.2f} | choices on {m['cand']*100:3.0f}% of days, orders on {m['actday']*100:3.0f}%")
