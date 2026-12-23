"""Trading rules on top of a screener. Buy at the next open, one check a day, sale money usable next day, no dividends counted
(so results are slightly low). Positions: maxpos equal slots. Trading cost per side depends on the era (wide spreads in the old days)."""
from round_screen import *
COST = np.array([.003 if d < '2001-04-09' else .0012 if d < '2005' else .0008 if d < '2010' else .0005 for d in dates])   # judgement call: fractions quoted until 2001

@njit(cache=True)
def simc(O, C, score, exitsig, size, t0, t1, maxpos, maxhold, take, stop, slip):
    """Same engine as daily/dt.py's sim (which was checked against an independent rebuild), with the cost given per day."""
    S = O.shape[1]; cash, uns = 1.0, 0.0; sh = np.zeros(S); px = np.zeros(S); held = np.zeros(S, np.int64); bt = np.zeros(S, np.int64); last = np.zeros(S); sell = np.zeros(S, np.bool_)
    n = t1 - t0 + 1; eq = np.zeros(n); act = np.zeros(n, np.int64); buysn = np.zeros(n, np.int64); tr = np.zeros((40000, 6)); nt = 0
    for t in range(t0, t1 + 1):
        cash += uns; uns = 0.0; val = 0.0; npos = 0
        for s in range(S):
            if sh[s] > 0: val += sh[s] * last[s]; npos += 1
        eqo = cash + val
        for s in range(S):
            if sh[s] > 0 and sell[s] and not np.isnan(O[t, s]):
                p = O[t, s] * (1 - slip[t]); uns += sh[s] * p
                tr[nt, 0] = s; tr[nt, 1] = bt[s]; tr[nt, 2] = t; tr[nt, 3] = p / px[s] - 1; tr[nt, 4] = held[s]; tr[nt, 5] = sh[s] * px[s] / eqo; nt += 1
                sh[s] = 0; sell[s] = False; npos -= 1; act[t - t0] += 1
        if t > t0:
            done = np.zeros(S, np.bool_)
            while npos < maxpos:
                best = -1; bv = -1e18
                for s in range(S):
                    v = score[t - 1, s]
                    if not done[s] and sh[s] == 0 and not np.isnan(v) and v > bv and not np.isnan(O[t, s]): bv = v; best = s
                if best < 0: break
                done[best] = True; want = eqo / maxpos * size[t - 1, best]; a = min(cash, want)
                if a < want / 2 * .999: break                 # not enough settled cash for a worthwhile buy
                px[best] = O[t, best] * (1 + slip[t]); sh[best] = a / px[best]; cash -= a; bt[best] = t; held[best] = 0; last[best] = O[t, best]; npos += 1; act[t - t0] += 1; buysn[t - t0] += 1
        val = 0.0
        for s in range(S):
            if sh[s] > 0:
                held[s] += 1
                if not np.isnan(C[t, s]):
                    last[s] = C[t, s]; g = C[t, s] / px[s] - 1
                    if exitsig[t, s] or held[s] >= maxhold or (not np.isnan(take) and g > take) or (not np.isnan(stop) and g < -stop): sell[s] = True
                val += sh[s] * last[s]
        eq[t - t0] = cash + uns + val
    return eq, tr[:nt], act, buysn
SPYC, SPY50, SPY200, SPYV = M['c'][:, 0], M['s50'][:, 0], M['s200'][:, 0], M['vol20'][:, 0] * np.sqrt(252) * 100
_c = {}
def screen_scores(W, only=None, tag=None):
    """Score matrix: NaN when the screener says no, else the ranking value. Also returns the pool."""
    key = (W['N'], tag)
    if key not in _c: E = eligible(W['N'], only); _c[key] = (E, quality(E), {**rankers(E), **blends(E)})
    E, Q, R = _c[key]; p = W['screen']; return np.where(combine(E, *p[:3], Q), np.round(R[p[3]].astype(float), 5), np.nan), E      # rounded so exact ties go alphabetically
def exit_sig(e):
    m = M
    return {'none': np.zeros((T, S), bool), 'rsi50': m['rsi2'] > 50, 'rsi70': m['rsi2'] > 70, 'rsi90': m['rsi2'] > 90, 'sma5': m['c'] > m['s5'], 'sma20': m['c'] > m['s20'], 'up': m['ret1'] > 0,
            'ibs': m['ibs'] > .8, 'macd': m['mhist'] > 0, 'below200': m['d200'] < 0, 'fib_back_to_high': m['fib20'] < .236}[e]
def guard(sc, g):
    if g == 'none': return sc
    ok = {'spy200': SPYC > SPY200, 'spy50': SPYC > SPY50, 'vol30': SPYV < 30, 'vol20': SPYV < 20}[g]; return np.where(ok[:, None], sc, np.nan)
def sizes(v):
    return np.ones((T, S)) if not v else np.clip(v / np.nan_to_num(M['vol20'], nan=1.0), .4, 1.0).astype(float)
def run(p, W, a, b, sc=None, raw=False, slip=None):
    if sc is None: sc = screen_scores(W)[0]
    s2 = guard(sc, p.get('guard', 'none')).astype(float); t0, t1 = span(a, b)
    out = simc(M['o'], M['c'], s2, exit_sig(p['exit']), sizes(p.get('vsize', 0)), t0, t1, p['maxpos'], p['maxhold'], p['take'], p['stop'], COST if slip is None else np.full(T, slip))
    m = stats(*out, s2, t0, t1, dates); return (m, out) if raw else m
def spy(a, b):
    t0, t1 = span(a, b); e = SPYC[t0:t1 + 1] / SPYC[t0 - 1]; y = (t1 - t0 + 1) / 252
    return f"SPY held, price only: {(e[-1] ** (1 / y) - 1) * 100:+.1f}%/yr, maxDD {(e / np.maximum.accumulate(e) - 1).min() * 100:.0f}%"
def pool_hold(E, a, b):
    """Every stock in the pool, equally, every day, no costs: shows how much of the result is just the stock list."""
    t0, t1 = span(a, b); r = np.where(np.vstack([E[:1] * False, E[:-1]]), M['ret1'], np.nan)[t0:t1 + 1]; e = np.cumprod(1 + np.nan_to_num(np.nanmean(r, 1))); y = (t1 - t0 + 1) / 252
    return f"whole pool held equally: {(e[-1] ** (1 / y) - 1) * 100:+.1f}%/yr, maxDD {(e / np.maximum.accumulate(e) - 1).min() * 100:.0f}%"
def random_control(p, E, a, b, n=40, seed=1):
    g = np.random.default_rng(seed); r = [run(p, None, a, b, sc=np.where(E, g.random((T, S)), np.nan)) for _ in range(n)]
    c = np.array([x['cagr'] for x in r]); w = np.array([x['win'] for x in r]); return c, w
AX = ('exit', 'maxhold', 'take', 'stop', 'maxpos', 'guard', 'vsize')
def short(p): return ' '.join(f"{k}={p[k]}" for k in AX if str(p[k]) not in ('nan', 'none') or k == 'exit')
