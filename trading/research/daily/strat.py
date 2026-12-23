"""Turns a parameter dict into entry scores, exit signals and sizes."""
import numpy as np
from dt import *
dates, syms, M = load()
J = {s: i for i, s in enumerate(syms)}
T, S = M['c'].shape
SPYUP = (M['c'][:, J['SPY']] > M['sma50'][:, J['SPY']])
SPY200 = (M['c'][:, J['SPY']] > M['sma200'][:, J['SPY']])
READY = M['n'] >= 200
def ti(d):   # first index on/after date
    return next((i for i, x in enumerate(dates) if x >= d), T)
def span(a, b):
    return ti(a), ti(b + '~') - 1 if ti(b + '~') < T else T - 1
UNI = {'nocom': NOCOM, 'nocom+inv': NOCOM + INV, 'eq': EQ, 'eq+inv': EQ + INV, 'base': BASE, 'base+inv': BASE + INV, 'base+safe': BASE + SAFE, 'all': BASE + INV + SAFE}
MASK = {k: np.array([s in v for s in syms]) for k, v in UNI.items()}
YLD = np.array([YIELD.get(s, 0.0) / 252 for s in syms])


def trend(kind):
    c = M['c']
    return {'none': np.ones((T, S), bool), '200': c > M['sma200'], '50+200': (c > M['sma50']) & (c > M['sma200']),
            '100': c > M['sma100'], '50>200': M['sma50'] > M['sma200'],
            '50>200+200': (M['sma50'] > M['sma200']) & (c > M['sma200']),
            '200up': M['sma200'] > np.vstack([np.full((20, S), np.nan), M['sma200'][:-20]])}[kind]


def osc(kind):
    """Lower = more oversold, for every indicator."""
    return {'rsi2': M['rsi2'], 'rsi3': M['rsi3'], 'rsi4': M['rsi4'], 'ibs': M['ibs'] * 100, 'crsi': M['crsi'] / 2,
            'dd3': 50 + 25 * M['dd3'], 'z20': 50 + 20 * M['z20'], 'rsi2+ibs': (M['rsi2'] + M['ibs'] * 100) / 2}[kind]


def signals(p):
    """p: ind, thr, trend, uni, regime ('spy50','spy200','none','adapt'), weak_thr / weak_trend / weak_size when adapt."""
    x = osc(p['ind']); ok = READY & MASK[p['uni']][None, :]
    with np.errstate(invalid='ignore'):
        sig = ok & trend(p['trend']) & (x < p['thr'])
    size = np.ones((T, S))
    if p['regime'] == 'spy50':
        sig &= SPYUP[:, None]
    elif p['regime'] == 'spy200':
        sig &= SPY200[:, None]
    elif p['regime'] == 'adapt':
        with np.errstate(invalid='ignore'):
            weak = ok & trend(p['weak_trend']) & (x < p['weak_thr'])
        sig = np.where(SPYUP[:, None], sig, weak); size[~SPYUP] = p['weak_size']
    g = p.get('guard', 'none')
    if g.startswith('vol'):          # panic guard: no new buys while SPY's 20-day volatility is above this (% a year)
        sig = sig & ~(M['vol20'][:, J['SPY']] * np.sqrt(252) * 100 > float(g[3:]))[:, None]
    if p.get('vsize'):               # smaller positions in funds that move more than 1.2% a day
        size = size * np.clip(0.012 / np.nan_to_num(M['vol20'], nan=1.0), 0.4, 1.0)
    rank = {'osc': -x, 'vol': M['vol20'], 'lowvol': -M['vol20'], 'mom': M['c'] / M['sma200']}[p.get('rank', 'osc')]
    return np.where(sig, rank, np.nan), size


def exits(p):
    e = p['exit']
    with np.errstate(invalid='ignore'):
        if e.startswith('rsi'): return M['rsi2'] > float(e[3:])
        if e.startswith('sma'): return M['c'] > M[e]
        if e == 'up': return M['ret1'] > 0
        if e == 'ibs': return M['ibs'] > 0.8
    return np.zeros((T, S), bool)


def weak(out, t0):
    """Trades whose buy signal came on a day SPY closed below its 50-day average."""
    tr = out[1]; w = ~SPYUP[tr[:, 1].astype(int) - 1]; r = tr[w, 3]
    return dict(n=len(r), win=(r > 0).mean() if len(r) else np.nan, avg=r.mean() if len(r) else np.nan,
                pf=r[r > 0].sum() / -r[r <= 0].sum() if (r <= 0).any() else np.nan)


def run(p, a, b, slip=None, settle=True, raw=False):
    sc, sz = signals(p); t0, t1 = span(a, b)
    out = sim(M['o'], M['c'], sc, exits(p), sz, t0, t1, p['maxpos'], p['maxhold'], p.get('take', np.nan), p.get('stop', np.nan),
              p.get('slip', 0.0005) if slip is None else slip, settle, p.get('minfrac', 0.013), YLD)
    m = stats(*out, sc, t0, t1, dates)
    return (m, out) if raw else m


CUR = dict(ind='rsi2', thr=10, trend='50+200', uni='base', regime='spy50', exit='rsi70', maxhold=10, maxpos=3)
if __name__ == '__main__':
    for settle in (False, True):
        print('settle T+1' if settle else 'instant cash')
        for a, b in (('2022-01-03', '2026-12-18'), ('2009-01-02', '2015-12-31')):
            print('  current', a[:4], b[:4], fmt(run(CUR, a, b, settle=settle)))
