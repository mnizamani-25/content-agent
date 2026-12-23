"""Second, separate implementation of the final screener and rules in plain Python/pandas. Must give the same trades as the fast engine.
Usage: check.py START END"""
import pickle, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from data import clean, BARS
a, b = sys.argv[1:3]; TAKE, STOP, HOLD, POS, EXIT, VT = .06, .10, 20, 3, 90, .02
raw, _ = clean(pickle.load(open(BARS, 'rb'))); days = sorted(raw['SPY']); X = {}
for s, v in raw.items():
    if s == 'SPY': continue
    d = pd.DataFrame.from_dict(v, orient='index', columns=['o', 'h', 'l', 'c', 'v']).sort_index(); d = d[d.index.isin(days)]
    if len(d) < 260: continue
    c = d.c; ch = c.diff()
    def rs(x, n):                                       # Wilder average: simple mean first, then smoothing
        x = x.values; r = np.full(len(x), np.nan); r[n] = x[1:n + 1].mean()
        for i in range(n + 1, len(x)): r[i] = r[i - 1] + (x[i] - r[i - 1]) / n
        return r
    u, w = rs(ch.clip(lower=0), 2), rs(-ch.clip(upper=0), 2); d['rsi'] = np.where(w == 0, 100, 100 * u / (u + w))
    e = lambda x, n: x.ewm(alpha=2 / (n + 1), adjust=False).mean()
    macd = e(c, 12) - e(c, 26); d['hist'] = (macd - e(macd, 9)) / c
    d['mom'] = c.shift(21) / c.shift(252) - 1
    r = c.pct_change().fillna(0); d['vol'] = r.rolling(20).std(ddof=0); d['r5'] = (c / c.shift(5) - 1) / (d.vol * 5 ** .5)
    W = lambda x: x.ewm(alpha=1 / 14, adjust=False).mean()
    pc = c.shift(1).fillna(c.iloc[0]); tr = pd.concat([d.h - d.l, (d.h - pc).abs(), (d.l - pc).abs()], axis=1).max(axis=1)
    um, dm = d.h.diff().fillna(0), -d.l.diff().fillna(0); atr = W(tr)
    p, m = W(um.where((um > dm) & (um > 0), 0)) / atr, W(dm.where((dm > um) & (dm > 0), 0)) / atr
    d['adx'] = 100 * W(((p - m).abs() / (p + m).where(p + m > 0, 1)).fillna(0)); d['dv'] = (c * d.v).rolling(60).median(); d['n'] = range(len(d)); X[s] = d
def panel(k): return pd.DataFrame({s: d[k] for s, d in X.items()}).reindex(days)
P = {k: panel(k) for k in ('o', 'c', 'rsi', 'hist', 'mom', 'r5', 'adx', 'dv', 'vol', 'n')}
def ranked(x): r = x.rank(method='first') - 1; return r / max(x.notna().sum() - 1, 1)
cost = lambda t: .003 if t < '2001-04-09' else .0012 if t < '2005' else .0008 if t < '2010' else .0005
def buylist(t):
    q = {k: P[k].loc[t] for k in P}; pool = q['dv'][q['n'] >= 252].dropna().sort_values(ascending=False).index[:100]
    g = lambda k, sg=1: ranked(sg * q[k][pool]); sc = g('mom') + .5 * (g('rsi', -1) + g('r5', -1)) / 2 + .5 * g('hist', -1)
    ok = (q['mom'][pool] > 0) & (q['rsi'][pool] < 30) & (q['adx'][pool] > 20); z = sc[ok].dropna().round(5); return z.sort_index().sort_values(ascending=False, kind='stable')
if __name__ == '__main__':
    span = [t for t in days if a <= t <= b]; cash, due = 1.0, 0.0; H = {}; trades = []; prev = None; eq = 1.0
    for t in span:
        cash += due; due = 0; O, C = P['o'].loc[t], P['c'].loc[t]; eqo = cash + sum(h['sh'] * h['last'] for h in H.values())
        for s in [s for s, h in H.items() if h['sell'] and O[s] == O[s]]:
            h = H.pop(s); p = O[s] * (1 - cost(t)); due += h['sh'] * p; trades.append((s, h['t'], t, p / h['px'] - 1))
        if prev:
            for s in buylist(prev).index:
                if len(H) >= POS: break
                if s in H or O[s] != O[s]: continue
                want = eqo / POS * min(1, max(.4, VT / P['vol'].loc[prev, s])); amt = min(cash, want)
                if amt < want / 2 * .999: break
                H[s] = dict(sh=amt / (O[s] * (1 + cost(t))), px=O[s] * (1 + cost(t)), t=t, k=0, last=O[s], sell=False); cash -= amt
        for s, h in H.items():
            h['k'] += 1
            if C[s] == C[s]:
                h['last'] = C[s]; g = C[s] / h['px'] - 1; h['sell'] = h['sell'] or P['rsi'].loc[t, s] > EXIT or h['k'] >= HOLD or g > TAKE or g < -STOP
        eq = cash + due + sum(h['sh'] * h['last'] for h in H.values()); prev = t
    r = np.array([x[3] for x in trades]); print(f'rebuild     : {len(r)} trades, win {np.mean(r > 0) * 100:.2f}%, total {100 * (eq - 1):+.2f}%')
    from strat import run, screen_scores, dates, syms
    W = dict(screen=('mom12up', 'rsi2<30', 'trending(adx>20)', 'mix mom1 dip0.5 vol0 macd0.5 fib0'), N=100)
    m, out = run(dict(exit='rsi90', maxhold=HOLD, take=TAKE, stop=STOP, maxpos=POS, guard='none', vsize=VT), W, a, b, raw=True)
    fast = {(syms[int(x[0])], dates[int(x[1])], dates[int(x[2])]) for x in out[1]}; mine = {x[:3] for x in trades}
    print(f"fast engine : {m['n']} trades, win {m['win'] * 100:.2f}%, total {m['ret'] * 100:+.2f}%\nidentical trades: {len(fast & mine)}, only in one version: {len(fast ^ mine)}", sorted(fast ^ mine)[:6])
