"""Daily-bar portfolio backtester for small accounts (fractional shares, no commission).

Signals use the close of day t; orders fill at the open of day t+1 with slippage.
Exits are checked on each close (except stops, which fill intraday at the stop or the open if it gaps through).
"""
import json, itertools, math, sys
import numpy as np

DATA = '/tmp/claude-0/s/472803025735/scratchpad/bt/data/'


def load(group):
    raw = json.load(open(DATA + group + '.json'))
    out = {}
    for s, bars in raw.items():
        if len(bars) < 260:
            continue  # need history for 200-day average
        a = np.array([b[1:] for b in bars], dtype=float)
        out[s] = dict(d=[b[0] for b in bars], o=a[:, 0], h=a[:, 1], l=a[:, 2], c=a[:, 3], v=a[:, 4])
    return out


def sma(x, n):
    r = np.full_like(x, np.nan)
    if len(x) >= n:
        cs = np.cumsum(np.insert(x, 0, 0))
        r[n - 1:] = (cs[n:] - cs[:-n]) / n
    return r


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = np.zeros_like(c), np.zeros_like(c)
    au[n], ad[n] = up[1:n + 1].mean(), dn[1:n + 1].mean()
    for i in range(n + 1, len(c)):
        au[i] = (au[i - 1] * (n - 1) + up[i]) / n
        ad[i] = (ad[i - 1] * (n - 1) + dn[i]) / n
    r = 100 - 100 / (1 + au / np.where(ad == 0, 1e-12, ad))
    r[:n] = np.nan
    return r


def prep(u):
    for s, x in u.items():
        c = x['c']
        x['sma200'], x['sma50'], x['sma20'], x['sma5'] = sma(c, 200), sma(c, 50), sma(c, 20), sma(c, 5)
        x['rsi2'], x['rsi14'] = rsi(c, 2), rsi(c, 14)
        x['hi20'] = np.array([c[max(0, i - 19):i + 1].max() for i in range(len(c))])
        x['hi50'] = np.array([c[max(0, i - 49):i + 1].max() for i in range(len(c))])
        x['vol20'] = sma(x['v'], 20)
        x['ret63'] = np.r_[np.full(63, np.nan), c[63:] / c[:-63] - 1]
        x['ret126'] = np.r_[np.full(126, np.nan), c[126:] / c[:-126] - 1]
        x['idx'] = {d: i for i, d in enumerate(x['d'])}
    return u


# ---------- entry signals: return score (higher = better) or None ----------

def sig_pullback(x, i, p):
    """Buy a short dip inside an uptrend (RSI-2 mean reversion)."""
    c = x['c'][i]
    if not (c > x['sma200'][i]):
        return None
    if p.get('trend50') and not (c > x['sma50'][i]):
        return None
    if x['rsi2'][i] < p['rsi_in']:
        return -x['rsi2'][i]
    return None


def sig_breakout(x, i, p):
    """Buy a new N-day closing high on above-average volume, in an uptrend."""
    c = x['c'][i]
    hi = x['hi20'] if p['lookback'] == 20 else x['hi50']
    if c >= hi[i] and c > x['sma50'][i] > x['sma200'][i] and x['v'][i] > p['rvol'] * x['vol20'][i]:
        return x['v'][i] / x['vol20'][i]
    return None


def sig_momentum(x, i, p):
    c = x['c'][i]
    if c > x['sma200'][i] and x['ret126'][i] > 0:
        return 0.5 * x['ret63'][i] + 0.5 * x['ret126'][i]
    return None


SIGNALS = dict(pullback=sig_pullback, breakout=sig_breakout, momentum=sig_momentum)


def run(u, start, end, p, cash0=75.0, verbose=False):
    sig = SIGNALS[p['kind']]
    dates = sorted({d for x in u.values() for d in x['d'] if start <= d <= end})
    cash, pos, trades, equity = cash0, {}, [], []
    slip = p['slip']
    pending = []  # symbols to buy at next open
    pending_exit = set()
    last_rebal = None
    for di, d in enumerate(dates):
        # 1) fills at the open
        for s in list(pending_exit):
            x = u[s]; i = x['idx'].get(d)
            if i is None or s not in pos:
                continue
            q = pos.pop(s)
            px = x['o'][i] * (1 - slip)
            cash += q['sh'] * px
            trades.append((s, q['d'], d, q['px'], px))
            pending_exit.discard(s)
        free = p['maxpos'] - len(pos)
        buys = [s for s in pending if s not in pos][:max(free, 0)]
        for s in buys:
            x = u[s]; i = x['idx'].get(d)
            if i is None:
                continue
            eq = cash + sum(q['sh'] * u[t]['c'][u[t]['idx'].get(d, q['i'])] for t, q in pos.items())
            alloc = min(cash, eq / p['maxpos'])
            if alloc < 1:
                continue
            px = x['o'][i] * (1 + slip)
            pos[s] = dict(sh=alloc / px, px=px, d=d, i=i, n=0, hi=px)
            cash -= alloc
        pending = []
        # 2) intraday stops, close-based exits
        for s in list(pos):
            x = u[s]; i = x['idx'].get(d)
            if i is None:
                continue
            q = pos[s]; q['n'] += 1; q['i'] = i
            q['hi'] = max(q['hi'], x['h'][i])
            stop = None
            if p.get('stop'):
                stop = q['px'] * (1 - p['stop'])
            if p.get('trail'):
                stop = max(stop or 0, q['hi'] * (1 - p['trail']))
            if stop and x['l'][i] <= stop:
                px = min(x['o'][i], stop) * (1 - slip)
                cash += q['sh'] * px
                trades.append((s, q['d'], d, q['px'], px)); pos.pop(s)
                continue
            if p.get('target') and x['h'][i] >= q['px'] * (1 + p['target']):
                px = max(x['o'][i], q['px'] * (1 + p['target'])) * (1 - slip)
                cash += q['sh'] * px
                trades.append((s, q['d'], d, q['px'], px)); pos.pop(s)
                continue
            c = x['c'][i]; ex = False
            if p['kind'] == 'pullback':
                ex = (p['exit'] == 'sma5' and c > x['sma5'][i]) or (p['exit'] == 'rsi' and x['rsi2'][i] > 70) \
                     or (p['exit'] == 'profit' and c > q['px'])
            elif p['kind'] == 'breakout':
                ex = c < x['sma20'][i] if p['exit'] == 'sma20' else c < x['sma50'][i]
            if q['n'] >= p.get('maxhold', 999):
                ex = True
            if ex:
                pending_exit.add(s)
        # 3) momentum: monthly rebalance
        if p['kind'] == 'momentum':
            m = d[:7]
            if m != last_rebal and di + 1 < len(dates) and dates[di + 1][:7] != m:
                pass
            if last_rebal != m:
                last_rebal = m
                sc = []
                for s, x in u.items():
                    i = x['idx'].get(d)
                    if i is None or i < 200:
                        continue
                    v = sig(x, i, p)
                    if v is not None:
                        sc.append((v, s))
                top = [s for _, s in sorted(sc, reverse=True)[:p['maxpos']]]
                for s in pos:
                    if s not in top:
                        pending_exit.add(s)
                pending = [s for s in top if s not in pos]
        else:
            sc = []
            for s, x in u.items():
                if s in pos:
                    continue
                i = x['idx'].get(d)
                if i is None or i < 200 or x['c'][i] < p.get('minpx', 0):
                    continue
                v = sig(x, i, p)
                if v is not None:
                    sc.append((v, s))
            pending = [s for _, s in sorted(sc, reverse=True)]
        eq = cash + sum(q['sh'] * u[s]['c'][q['i']] for s, q in pos.items())
        equity.append(eq)
    # mark open positions to market as trades
    for s, q in pos.items():
        trades.append((s, q['d'], dates[-1] + '*', q['px'], u[s]['c'][q['i']]))
    eqa = np.array(equity)
    dd = (eqa / np.maximum.accumulate(eqa) - 1).min() if len(eqa) else 0
    rets = [b / a - 1 for *_, a, b in trades]
    wins = [r for r in rets if r > 0]
    return dict(trades=len(rets), win=len(wins) / len(rets) if rets else 0,
                avg_win=np.mean(wins) if wins else 0,
                avg_loss=np.mean([r for r in rets if r <= 0]) if len(wins) < len(rets) else 0,
                ret=eqa[-1] / cash0 - 1 if len(eqa) else 0, dd=dd, final=eqa[-1] if len(eqa) else cash0,
                tlist=trades)


def buyhold(u, s, start, end):
    x = u[s]; i0 = next(i for i, d in enumerate(x['d']) if d >= start)
    i1 = max(i for i, d in enumerate(x['d']) if d <= end)
    c = x['c'][i0:i1 + 1]
    return c[-1] / x['o'][i0] - 1, (c / np.maximum.accumulate(c) - 1).min()
