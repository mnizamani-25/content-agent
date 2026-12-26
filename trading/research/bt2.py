"""Backtester v2: regime filters from other markets (SPY, Bitcoin, the dollar), any universe,
walk-forward re-tuning. Daily bars; signal on close, fill next open with slippage."""
import json, itertools
import numpy as np

DATA = '/tmp/claude-0/s/472803025735/scratchpad/bt/data/'


def sma(x, n):
    r = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.cumsum(np.insert(x, 0, 0)); r[n - 1:] = (cs[n:] - cs[:-n]) / n
    return r


def rsi(c, n):
    d = np.diff(c, prepend=c[0]); up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = np.zeros_like(c), np.zeros_like(c)
    if len(c) <= n + 1:
        return np.full(len(c), np.nan)
    au[n], ad[n] = up[1:n + 1].mean(), dn[1:n + 1].mean()
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n; ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    r = 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad)); r[:n] = np.nan
    return r


def rollmax(c, n):
    from numpy.lib.stride_tricks import sliding_window_view
    r = np.full(len(c), np.nan)
    if len(c) >= n:
        r[n - 1:] = sliding_window_view(c, n).max(axis=1)
    return r


def load(group, syms=None, min_bars=260):
    raw = json.load(open(DATA + group + '.json'))
    out = {}
    for s, bars in raw.items():
        if (syms and s not in syms) or len(bars) < min_bars:
            continue
        a = np.array([b[1:] for b in bars], dtype=float)
        x = dict(d=[b[0] for b in bars], o=a[:, 0], h=a[:, 1], l=a[:, 2], c=a[:, 3], v=a[:, 4])
        c = x['c']
        for n in (5, 20, 50, 200):
            x[f'sma{n}'] = sma(c, n)
        x['rsi2'] = rsi(c, 2)
        x['hi20'], x['hi50'] = rollmax(c, 20), rollmax(c, 50)
        x['vol20'] = sma(x['v'], 20)
        x['idx'] = {d: i for i, d in enumerate(x['d'])}
        out[s] = x
    return out


REF = None  # regime reference series (SPY, GBTC, UUP...)


def regime_ok(d, rules):
    for sym, n, side in rules:
        x = REF[sym]; i = x['idx'].get(d)
        if i is None:
            # use most recent prior bar (e.g. stock holiday vs. fund calendar mismatch)
            return False
        above = x['c'][i] > x[f'sma{n}'][i]
        if (side == 'above') != above:
            return False
    return True


def signal(x, i, p):
    c = x['c'][i]
    if p['kind'] == 'pullback':
        if not c > x['sma200'][i]:
            return None
        if p.get('trend50', True) and not c > x['sma50'][i]:
            return None
        return -x['rsi2'][i] if x['rsi2'][i] < p['rsi_in'] else None
    # breakout
    hi = x['hi20'] if p['lookback'] == 20 else x['hi50']
    if c >= hi[i] and c > x['sma50'][i] > x['sma200'][i] and x['v'][i] > p['rvol'] * x['vol20'][i]:
        return x['v'][i] / x['vol20'][i]
    return None


def run(u, start, end, p, cash0=75.0, state=None):
    """Returns stats. `state` lets walk-forward carry cash/positions across windows."""
    dates = sorted({d for x in u.values() for d in x['d'] if start <= d <= end})
    if state is None:
        state = dict(cash=cash0, pos={}, pending=[], pexit=set())
    cash, pos, pending, pexit = state['cash'], state['pos'], state['pending'], state['pexit']
    eq_start = None
    slip, trades, equity = p['slip'], [], []
    reg = p.get('regime', [])
    for d in dates:
        # exits at open
        for s in list(pexit):
            x = u[s]; i = x['idx'].get(d)
            if i is None or s not in pos:
                continue
            q = pos.pop(s); px = x['o'][i] * (1 - slip); cash += q['sh'] * px
            trades.append((s, q['d'], d, q['px'], px)); pexit.discard(s)
        # entries at open
        free = p['maxpos'] - len(pos)
        for s in [s for s in pending if s not in pos][:max(free, 0)]:
            x = u[s]; i = x['idx'].get(d)
            if i is None:
                continue
            eq = cash + sum(q['sh'] * u[t]['c'][q['i']] for t, q in pos.items())
            alloc = min(cash, eq / p['maxpos'])
            if alloc < 1:
                continue
            px = x['o'][i] * (1 + slip)
            pos[s] = dict(sh=alloc / px, px=px, d=d, i=i, n=0, hi=px); cash -= alloc
        pending = []
        for s in list(pos):
            x = u[s]; i = x['idx'].get(d)
            if i is None:
                continue
            q = pos[s]; q['n'] += 1; q['i'] = i
            stop = q['px'] * (1 - p['stop']) if p.get('stop') else None
            if stop and x['l'][i] <= stop:
                px = min(x['o'][i], stop) * (1 - slip); cash += q['sh'] * px
                trades.append((s, q['d'], d, q['px'], px)); pos.pop(s); pexit.discard(s); continue
            if p.get('target') and x['h'][i] >= q['px'] * (1 + p['target']):
                px = max(x['o'][i], q['px'] * (1 + p['target'])) * (1 - slip); cash += q['sh'] * px
                trades.append((s, q['d'], d, q['px'], px)); pos.pop(s); pexit.discard(s); continue
            c = x['c'][i]
            if p['kind'] == 'pullback':
                ex = (p['exit'] == 'sma5' and c > x['sma5'][i]) or (p['exit'] == 'rsi' and x['rsi2'][i] > p.get('rsi_out', 70))
            else:
                ex = c < x[p['exit']][i]
            if ex or q['n'] >= p.get('maxhold', 999):
                pexit.add(s)
        if not reg or regime_ok(d, reg):
            sc = []
            for s, x in u.items():
                if s in pos:
                    continue
                i = x['idx'].get(d)
                if i is None or i < 200 or x['c'][i] < p.get('minpx', 0):
                    continue
                v = signal(x, i, p)
                if v is not None:
                    sc.append((v, s))
            pending = [s for _, s in sorted(sc, reverse=True)]
        eq = cash + sum(q['sh'] * u[s]['c'][q['i']] for s, q in pos.items())
        if eq_start is None:
            eq_start = eq
        equity.append(eq)
    state.update(cash=cash, pos=pos, pending=pending, pexit=pexit)
    eqa = np.array(equity) if equity else np.array([eq_start or cash0])
    rets = [b / a - 1 for *_, a, b in trades]
    wins = [r for r in rets if r > 0]
    return dict(trades=len(rets), win=len(wins) / len(rets) if rets else 0,
                avg_win=np.mean(wins) if wins else 0,
                avg_loss=np.mean([r for r in rets if r <= 0]) if len(wins) < len(rets) else 0,
                ret=eqa[-1] / eqa[0] - 1 if eq_start else 0,
                dd=(eqa / np.maximum.accumulate(eqa) - 1).min(), final=eqa[-1], eq=eqa,
                tlist=trades, rets=rets)


def fmt(r):
    return (f"trades {r['trades']:4d}  win {r['win']*100:5.1f}%  avgW {r['avg_win']*100:6.2f}%  "
            f"avgL {r['avg_loss']*100:7.2f}%  ret {r['ret']*100:7.1f}%  maxDD {r['dd']*100:6.1f}%")


def grid(base, **axes):
    for vals in itertools.product(*axes.values()):
        p = dict(base); p.update(zip(axes, vals)); yield p


def buyhold(x, start, end):
    i0 = next(i for i, d in enumerate(x['d']) if d >= start)
    i1 = max(i for i, d in enumerate(x['d']) if d <= end)
    c = x['c'][i0:i1 + 1]
    return c[-1] / x['o'][i0] - 1, (c / np.maximum.accumulate(c) - 1).min()
