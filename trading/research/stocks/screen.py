"""Screener building blocks. A screener = who is allowed (most-traded names that day) + trend filter + setup filter + quality filter + ranking.
Quality is measured on what happens NEXT: buy at the next open, look at the close 5 trading days later, compared with the average stock in the same pool."""
import itertools, sys, warnings
import numpy as np
from numba import njit
from data import *
warnings.filterwarnings('ignore')
dates, syms, M = load(); T, S = M['c'].shape; J = {s: i for i, s in enumerate(syms)}
isold = np.array([s in OLD for s in syms])
def ti(d): return next((i for i, x in enumerate(dates) if x >= d), T)
def span(a, b): return ti(a), min(ti(b + '~'), T) - 1

def eligible(N=100, only=None):
    v = M['dvol'].copy(); v[:, 0] = np.nan; v[M['n'] < 252] = np.nan
    if only is not None: v[:, ~only] = np.nan
    r = (-np.nan_to_num(v, nan=-1)).argsort(1).argsort(1)
    return (r < N) & ~np.isnan(v)

def fwd(h):
    f = np.full((T, S), np.nan); f[:-h] = M['c'][h:]; e = np.full((T, S), np.nan); e[:-1] = M['o'][1:]; return f / e - 1

def pct(x, E):
    """Rank of each stock among that day's allowed stocks, 0 (lowest) to 1 (highest)."""
    y = np.where(E, x, np.nan); r = np.where(np.isnan(y), np.inf, y).argsort(1).argsort(1).astype(np.float32); n = (~np.isnan(y)).sum(1)[:, None]
    return np.where(np.isnan(y), np.nan, r / np.maximum(n - 1, 1))

m = M
TREND = {'any': None, 'above200': m['d200'] > 0, 'gold': m['gold'] > 0, 'above200+gold': (m['d200'] > 0) & (m['gold'] > 0),
         'above50+200': (m['d200'] > 0) & (m['d50'] > 0), 'mom12up': m['mom12'] > 0, 'below200': m['d200'] < 0}
SETUP = {'none': None,
         'rsi2<5': m['rsi2'] < 5, 'rsi2<10': m['rsi2'] < 10, 'rsi2<20': m['rsi2'] < 20, 'rsi2<30': m['rsi2'] < 30, 'rsi14<35': m['rsi14'] < 35, 'rsi14<45': m['rsi14'] < 45,
         'rsi14>55': m['rsi14'] > 55, 'ibs<.2': m['ibs'] < .2, 'ibs<.5': m['ibs'] < .5, 'ret5<-3%': m['ret5'] < -.03, 'ret5<-1sd': m['ret5v'] < -1, 'z20<-1': m['z20'] < -1, 'z20<-2': m['z20'] < -2,
         'stoch<.2': m['stoch'] < .2, 'mfi<30': m['mfi'] < 30,
         'macd_cross': m['mcross'] > 0, 'macd_above_signal': m['mhist'] > 0, 'macd_below_signal': m['mhist'] < 0, 'macd_below_turning_up': (m['mhist'] < 0) & (m['mhup'] > 0),
         'macd_above_zero': m['macd'] > 0, 'macd_above_zero+below_signal': (m['macd'] > 0) & (m['mhist'] < 0),
         'fib60_38-62': (m['fib60'] >= .382) & (m['fib60'] <= .618) & (m['swing60'] > 0), 'fib60_24-50': (m['fib60'] >= .236) & (m['fib60'] <= .5) & (m['swing60'] > 0),
         'fib60>62': m['fib60'] > .618, 'fib120_38-62': (m['fib120'] >= .382) & (m['fib120'] <= .618) & (m['swing120'] > 0), 'fib20_38-62': (m['fib20'] >= .382) & (m['fib20'] <= .618) & (m['swing20'] > 0),
         'fib60_near_level': ((abs(m['fib60'] - .382) < .03) | (abs(m['fib60'] - .5) < .03) | (abs(m['fib60'] - .618) < .03)) & (m['swing60'] > 0),
         'near_52w_high': m['hi52'] > .95, 'high_volume_drop': (m['rvol'] > 1.5) & (m['ret1'] < -.02), 'quiet_drop': (m['rvol'] < 1) & (m['ret5'] < -.02)}
def quality(E):
    pv = pct(m['vol20'], E); pm = pct(m['mom12'], E)
    return {'any': None, 'calm_half': pv < .5, 'not_wild': pv < .8, 'wild_half': pv >= .5, 'mom_top_half': pm > .5, 'mom_top30%': pm > .7, 'within25%ofhigh': m['hi52'] > .75, 'trending(adx>20)': m['adx'] > 20}
def rankers(E):
    P = lambda k, sgn=1: pct(sgn * m[k], E)
    mo, r2, lv, hi, r5, ib = P('mom12'), P('rsi2', -1), P('vol20', -1), P('hi52'), P('ret5v', -1), P('ibs', -1)
    return {'mom12': mo, 'mom6': P('mom6'), 'near_high': hi, 'calm': lv, 'wild': 1 - lv, 'dip_rsi2': r2, 'dip_ret5': r5, 'dip_ibs': ib, 'dip_rsi14': P('rsi14', -1), 'above200': P('d200'), 'fib_depth': P('fib60'),
            'macd_hist': P('mhist'), 'macd_hist_low': P('mhist', -1), 'mom+dip': mo + r2, 'mom+dip5': mo + r5, 'high+dip': hi + r2, 'mom+calm': mo + lv, 'mom+dip+calm': mo + r2 + lv, 'mom+dip+wild': mo + r2 + (1 - lv),
            'dip+wild': r2 + 1 - lv, 'mom+rsi2+ret5+ibs': mo + (r2 + r5 + ib) / 3, 'mom+fib+macdlow': mo + (P('fib60') + P('mhist', -1)) / 2}

@njit(cache=True)
def topk(ok, rk, f, base, t0, t1, K):
    """Per day: number of candidates, mean next-days return of the best K, and its excess over the pool."""
    n = np.zeros(t1 - t0 + 1); a = np.full(t1 - t0 + 1, np.nan); win = np.full(t1 - t0 + 1, np.nan)
    for t in range(t0, t1 + 1):
        used = np.zeros(ok.shape[1], np.bool_); c = 0
        for s in range(ok.shape[1]):
            if ok[t, s] and not np.isnan(rk[t, s]) and not np.isnan(f[t, s]): c += 1
        n[t - t0] = c; tot = 0.0; w = 0.0; k = min(K, c)
        for _ in range(k):
            b = -1; bv = -1e18
            for s in range(ok.shape[1]):
                if ok[t, s] and not used[s] and not np.isnan(rk[t, s]) and not np.isnan(f[t, s]) and rk[t, s] > bv: bv = rk[t, s]; b = s
            used[b] = True; tot += f[t, b]; w += f[t, b] > 0
        if k: a[t - t0] = tot / k; win[t - t0] = w / k
    return n, a, win

def measure(ok, rk, F, a, b, K=5, h=5):
    """F = (forward returns, pool mean per day). Edge = average extra 5-day return per pick over the pool; t uses non-overlapping sample size."""
    t0, t1 = span(a, b); t1 = min(t1, T - h - 1); n, x, w = topk(ok, rk, F[0], F[1], t0, t1, K); g = ~np.isnan(x)
    if g.sum() < 60: return dict(edge=np.nan, t=np.nan, cover=(n >= 3).mean(), raw=np.nan, win=np.nan, n=n.mean())
    e = (x - F[1][t0:t1 + 1])[g]
    return dict(edge=e.mean(), t=e.mean() / e.std() * np.sqrt(g.sum() / h), cover=(n >= 3).mean(), raw=x[g].mean(), win=w[g].mean(), n=n.mean())

def setup(N=100, only=None, h=5):
    E = eligible(N, only); f = fwd(h); return E, (f, np.nanmean(np.where(E, f, np.nan), 1)), quality(E), rankers(E)
def combine(E, tr, st, q, Q):
    ok = E
    for x in (TREND[tr], SETUP[st], Q[q]):
        if x is not None: ok = ok & x
    return ok
def show(p, m): return f"{p[0]:14s} {p[1]:28s} {p[2]:16s} rank {p[3]:18s} edge {m['edge']*100:+.2f}%/pick (t {m['t']:+.1f}) | up {m['win']*100:.0f}% | raw {m['raw']*100:+.2f}% | ≥3 names on {m['cover']*100:.0f}% of days, avg {m['n']:.0f}"
