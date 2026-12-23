"""Stock study: cleaned daily bars and indicators for ~225 US companies, Sep 1999 to Dec 2026.

Bars come from Robinhood (split-adjusted). The feed is good from 2008; before that it has missing splits and one-day
glitches, which would look like fake dips to a dip-buying rule, so clean() repairs or removes them.
Point-in-time rule: a stock can only be picked on a day it was already among the most-traded names THAT day."""
import json, os, sys
import numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'daily'))
import dt
from dt import sma, rsi, sim, stats, fmt

BARS = os.environ.get('STOCK_BARS', '/tmp/claude-0/s/472803025735/scratchpad/bt/stk/raw.pkl')
# Splits (or one special dividend) the feed missed: every price before the date is rescaled so the day itself is flat.
UNADJ = [('BAX', '2001-05-31'), ('ETR', '2001-05-03'), ('WMT', '2000-07-17'), ('BKNG', '2002-08-26'), ('NVDA', '2000-10-30'), ('ISRG', '2003-07-01'),
         ('KLAC', '2002-10-31'), ('ORLY', '2001-10-29'), ('TEVA', '2004-07-01'), ('USB', '1999-12-06'), ('WY', '2010-07-20'), ('JPM', '2000-06-12')]
BADDAYS = ['2003-01-03', '2005-03-23', '2005-09-15', '2006-12-21', '2007-02-13']   # days when many stocks have a wrong close at once
START = {'MOS': '2005-01-03', 'F': '2000-08-14', 'WEN': '2003-10-01'}                                    # earlier bars belong to another company or share class
DROP = ['PARA']                                                                     # ticker now belongs to a different company
# Big companies as of 2008 (S&P 100-type list written down without looking at later results), minus those that no longer trade.
OLD = """AA AAPL ABT AEP AIG ALL AMGN AXP BA BAC BAX BMY C CAT CL CMCSA COF COP COST CPB CSCO CVS CVX DIS ETR EXC F FDX GD GE GILD GOOGL GS HAL HD
HIG HON HPQ IBM INTC IP JNJ JPM KO LMT LOW MA MCD MDLZ MDT MET MMM MO MRK MS MSFT NKE NOV NSC ORCL OXY PEP PFE PG PM QCOM RF RTX SBUX SCHW SLB SO T TGT
TXN UNH UNP UPS USB V VZ WFC WMB WMT WY XOM XRX""".split()


def clean(raw):
    raw = {s: dict(v) for s, v in raw.items() if s not in DROP}; log = []
    for s, d in [x for x in START.items() if x[0] in raw]:
        raw[s] = {t: b for t, b in raw[s].items() if t >= d}
    for s, v in raw.items():
        for d in BADDAYS: v.pop(d, None)
        if s == 'SPY': continue
        k = sorted(v); c = np.array([v[t][3] for t in k])
        for i in range(1, len(k) - 1):          # one-day spike before 2008 that fully reverses: treat as a bad print
            if k[i] >= '2008': break
            a, b = c[i] / c[i - 1] - 1, c[i + 1] / c[i] - 1
            if abs(a) > .2 and a * b < 0 and abs((1 + a) * (1 + b) - 1) < abs(a) / 3:
                v.pop(k[i], None); log.append((s, k[i], round(a, 2)))
    for s, d in [x for x in UNADJ if x[0] in raw]:
        v = raw[s]; k = sorted(v); i = next(n for n, t in enumerate(k) if t >= d)
        f = v[k[i]][3] / v[k[i - 1]][3]
        for t in k[:i]:
            b = v[t]; v[t] = [x * f for x in b[:4]] + [b[4] / f]
    return raw, log


def ema(x, n):
    a = 2 / (n + 1); r = np.empty(len(x)); r[0] = x[0]
    for i in range(1, len(x)): r[i] = a * x[i] + (1 - a) * r[i - 1]
    return r


def roll(x, n, f):
    r = np.full(len(x), np.nan)
    if len(x) >= n: r[n - 1:] = f(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
    return r


def lag(x, n):
    r = np.full(len(x), np.nan)
    if len(x) > n: r[n:] = x[:-n]
    return r


def wilder(x, n):
    x = np.nan_to_num(x); r = np.empty(len(x)); r[0] = x[0]
    for i in range(1, len(x)): r[i] = r[i - 1] + (x[i] - r[i - 1]) / n
    return r


def indicators(o, h, l, c, v):
    D = dict(o=o, h=h, l=l, c=c); n = len(c); rng = np.where(h > l, h - l, 1)
    for k in (5, 20, 50, 200): D[f's{k}'] = sma(c, k)
    D['d200'] = c / D['s200'] - 1; D['d50'] = c / D['s50'] - 1; D['gold'] = D['s50'] / D['s200'] - 1
    D['mom12'] = lag(c, 21) / lag(c, 252) - 1; D['mom6'] = lag(c, 21) / lag(c, 126) - 1; D['mom1'] = c / lag(c, 21) - 1
    D['ret5'] = c / lag(c, 5) - 1; D['ret1'] = c / lag(c, 1) - 1
    D['hi52'] = c / roll(h, 252, np.max)
    D['rsi2'] = rsi(c, 2); D['rsi14'] = rsi(c, 14)
    D['ibs'] = np.where(h > l, (c - l) / rng, .5)
    sd = np.sqrt(np.clip(sma(c ** 2, 20) - D['s20'] ** 2, 1e-12, None)); D['z20'] = (c - D['s20']) / sd
    r = np.nan_to_num(D['ret1']); D['vol20'] = np.sqrt(np.clip(sma(r ** 2, 20) - sma(r, 20) ** 2, 1e-10, None))
    D['ret5v'] = D['ret5'] / (D['vol20'] * np.sqrt(5))
    m = ema(c, 12) - ema(c, 26); sg = ema(m, 9); D['macd'] = m / c; D['mhist'] = (m - sg) / c
    up = (m > sg) & (lag(m, 1) <= lag(sg, 1)); D['mcross'] = roll(up.astype(float), 3, np.max)      # bullish cross in last 3 days
    D['mhup'] = D['mhist'] - lag(D['mhist'], 1)
    for k in (20, 60, 120):                        # Fibonacci pullback depth: 0 = at the high, 1 = at the low of the range
        hh, ll = roll(h, k, np.max), roll(l, k, np.min); D[f'fib{k}'] = (hh - c) / np.where(hh > ll, hh - ll, 1)
        if n >= k:                                 # was the high made after the low? (a pullback inside an up-swing)
            W = np.lib.stride_tricks.sliding_window_view
            f = np.full(n, np.nan); f[k - 1:] = W(h, k).argmax(1) > W(l, k).argmin(1); D[f'swing{k}'] = f
    hh, ll = roll(h, 14, np.max), roll(l, 14, np.min); D['stoch'] = (c - ll) / np.where(hh > ll, hh - ll, 1)
    D['rvol'] = v / np.where(sma(v, 20) > 0, sma(v, 20), 1)
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))); atr = wilder(tr, 14)
    um, dm = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    pdi = wilder(np.where((um > dm) & (um > 0), um, 0), 14) / atr; mdi = wilder(np.where((dm > um) & (dm > 0), dm, 0), 14) / atr
    D['adx'] = wilder(abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, 1), 14) * 100
    tp = (h + l + c) / 3; mf = tp * v; pos = np.where(tp > np.r_[tp[0], tp[:-1]], mf, 0.0)
    D['mfi'] = 100 * sma(pos, 14) / np.where(sma(mf, 14) > 0, sma(mf, 14), 1)
    D['dvol'] = roll(c * v, 60, np.median); D['n'] = np.arange(n, dtype=float)
    return D


def load(cache=os.path.join(os.path.dirname(BARS), 'mat.npz')):
    if os.path.exists(cache) and os.path.getmtime(cache) > max(os.path.getmtime(BARS), os.path.getmtime(__file__)):
        z = np.load(cache, allow_pickle=True); return list(z['dates']), list(z['syms']), {k: z[k] for k in z.files if k not in ('dates', 'syms')}
    import pickle
    raw = pickle.load(open(BARS, 'rb')) if BARS.endswith('.pkl') else json.load(open(BARS))
    raw, log = clean(raw); print('bad one-day prints removed:', log)
    dates = sorted(raw['SPY']); ix = {d: i for i, d in enumerate(dates)}; syms = ['SPY'] + sorted(s for s in raw if s != 'SPY')
    M = {}
    for j, s in enumerate(syms):
        k = [t for t in sorted(raw[s]) if t in ix]; t = np.array([ix[x] for x in k]); a = np.array([raw[s][x] for x in k], float)
        for name, x in indicators(*a.T).items():
            M.setdefault(name, np.full((len(dates), len(syms)), np.nan, np.float32 if name not in ('o', 'c') else float))[t, j] = x
    np.savez(cache, dates=np.array(dates), syms=np.array(syms), **M)
    return dates, syms, M
