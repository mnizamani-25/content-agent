"""Three screener rounds. Each round tunes on its own training years only, then is judged once on the years that follow.
Round 1: one setup filter at a time, fixed rankings. Round 2: more history plus blended rankings with tunable weights.
Round 3: more history again plus the size of the stock pool. Usage: python3 round_screen.py 1|2|3|final"""
import pickle, time
from multiprocessing import Pool
from screen import *
RND = {'1': (('2000-10-02', '2008-12-31'), ('2009-01-02', '2013-12-31'), [('2000-10-02', '2003-12-31'), ('2004-01-02', '2006-12-29'), ('2007-01-03', '2008-12-31')]),
       '2': (('2000-10-02', '2013-12-31'), ('2014-01-02', '2018-12-31'), [('2000-10-02', '2004-12-31'), ('2005-01-03', '2009-12-31'), ('2010-01-04', '2013-12-31')]),
       '3': (('2000-10-02', '2018-12-31'), ('2019-01-02', '2023-12-29'), [('2000-10-02', '2006-12-29'), ('2007-01-03', '2012-12-31'), ('2013-01-02', '2018-12-31')]),
       'final': (('2000-10-02', '2023-12-29'), None, [('2000-10-02', '2006-12-29'), ('2007-01-03', '2012-12-31'), ('2013-01-02', '2018-12-31'), ('2019-01-02', '2023-12-29')])}

@njit(cache=True)
def fast(ok, order, f, base, t0, t1, K):
    x = np.full(t1 - t0 + 1, np.nan); c3 = 0
    for t in range(t0, t1 + 1):
        k = 0; tot = 0.0
        for q in range(order.shape[1]):
            s = order[t, q]
            if s < 0: break
            if ok[t, s] and not np.isnan(f[t, s]):
                tot += f[t, s]; k += 1
                if k == K: break
        if k >= 3: c3 += 1
        if k: x[t - t0] = tot / k - base[t]
    return x, c3 / (t1 - t0 + 1)

def orders(R):
    out = {}
    for k, r in R.items():
        o = (-np.where(np.isnan(r), -1e9, r)).argsort(1).astype(np.int16); o[np.take_along_axis(np.isnan(r), o.astype(int), 1)] = -1; out[k] = o
    return out

def blends(E):
    """Weighted mix: yearly momentum, short dip (2-day RSI + 5-day fall), volatility, MACD below its signal, Fibonacci depth."""
    P = lambda k, s=1: pct(s * M[k], E); mo, dip, wi, md, fb = P('mom12'), (P('rsi2', -1) + P('ret5v', -1)) / 2, P('vol20'), P('mhist', -1), P('fib60'); out = {}
    for a, b, c, d, e in itertools.product((.5, 1, 2), (0, .5, 1, 2), (0, .5, 1), (0, .5), (0, .5)): out[f'mix mom{a} dip{b} vol{c} macd{d} fib{e}'] = a * mo + b * dip + c * wi + d * md + e * fb
    return out

def work(a):
    st, q = a; res = []
    for tr in TREND:
        ok = combine(E, tr, st, q, Q)
        for rk, o in O.items():
            x, cov = fast(ok, o, F[0], F[1], t0, t1, 5)
            if cov < .8: continue
            bt = []
            for u, v in BL:
                y = x[u - t0:v - t0 + 1]; y = y[~np.isnan(y)]; bt.append(y.mean() / y.std() * np.sqrt(len(y) / 5) if len(y) > 50 else -9)
            y = x[~np.isnan(x)]; res.append(((tr, st, q, rk), y.mean(), y.mean() / y.std() * np.sqrt(len(y) / 5), min(bt), cov))
    return res

def pick(res):
    """Best t-value averaged half-and-half with its one-change-away relatives; must help in every training block."""
    d = {r[0]: r[2] for r in res}; sums = {}
    for p, t in d.items():
        for i in range(4): k = (i,) + p[:i] + p[i + 1:]; a = sums.setdefault(k, [0, 0]); a[0] += t; a[1] += 1
    out = []
    for r in res:
        if r[3] <= 0: continue
        p = r[0]; rel = [(sums[(i,) + p[:i] + p[i + 1:]][0] - r[2]) / max(sums[(i,) + p[:i] + p[i + 1:]][1] - 1, 1) for i in range(4)]
        out.append((.5 * r[2] + .5 * np.mean(rel), r))
    return sorted(out, key=lambda z: -z[0])

if __name__ == '__main__':
    k = sys.argv[1]; TRN, TST, B = RND[k]; best = []; tm = time.time()
    for N in ((50, 100, 150) if k == '3' else (100,)):      # round 3 settled on 100, so the final tune keeps it
        E, F, Q, R = setup(N)
        R = R if k == '1' else {**{x: R[x] for x in ('mom12', 'mom6', 'dip_rsi2', 'mom+dip', 'mom+rsi2+ret5+ibs', 'dip+wild')}, **blends(E)}
        if k in ('3', 'final'): R = {a: b for a, b in R.items() if not a.startswith('mix') or 'mom0.5' in a or 'mom1 ' in a}
        O = orders(R); t0, t1 = span(*TRN); t1 = min(t1, ti(TRN[1]) - 5); BL = [(span(*b)[0], min(span(*b)[1], t1)) for b in B]
        SET = list(SETUP) if k == '1' else [s for s in SETUP if s not in ('rsi2<5', 'z20<-2', 'mfi<30', 'fib20_38-62', 'fib120_38-62', 'near_52w_high', 'high_volume_drop', 'quiet_drop', 'macd_above_zero', 'rsi14<35')]
        with Pool(4) as p: res = [r for x in p.imap_unordered(work, [(s, q) for s in SET for q in Q]) for r in x]
        pk = pick(res); best += [(s, r, N) for s, r in pk[:300]]
        print(f'pool of {N}: {len(res)} screeners tried, {len(pk)} helped in every training block ({time.time()-tm:.0f}s)')
        ctx = {}
    best.sort(key=lambda z: -z[0]); done = {}
    def full(p, N, per):
        if N not in done: done[N] = setup(N); done[N] = done[N] + ({**done[N][3], **blends(done[N][0])},)
        E, F, Q, _, R = done[N]; return measure(combine(E, *p[:3], Q), R[p[3]], F, *per)
    print(f'Trained on {TRN[0][:4]}-{TRN[1][:4]}. Top 6:')
    for s, r, N in best[:6]: print(f'  N={N} score {s:.2f} ', show(r[0], full(r[0], N, TRN)))
    s, r, N = best[0]; W = dict(screen=r[0], N=N); pickle.dump(W, open(f'/tmp/claude-0/s/472803025735/scratchpad/bt/stk/scr{k}.pkl', 'wb'))
    if TST:
        print(f'UNSEEN {TST[0][:4]}-{TST[1][:4]}:'); print('  picked:', show(r[0], full(r[0], N, TST)))
        u = [full(x[1][0], x[2], TST)['edge'] for x in best[:20]]; print(f'  top 20 screeners on unseen years: {sum(v>0 for v in u)}/20 still beat the pool, median edge {np.median(u)*100:+.2f}%/pick')
