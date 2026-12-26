"""Final exam on 2024-2026, opened once after the contestants were locked."""
from search import *
A, B = '2009-01-02', '2023-12-29'; FA, FB = '2024-01-02', '2026-12-21'
SPLIT = [('2009-01-02', '2012-12-31'), ('2013-01-02', '2015-12-31'), ('2016-01-04', '2018-12-31'), ('2019-01-02', '2021-12-31'), ('2022-01-03', '2023-12-29'), (FA, FB)]
def b5(p): return run(p, *SPLIT[4])
def hold(a, b):
    t0, t1 = span(a, b); c = M['c'][t0:t1 + 1, J['SPY']]; r = c[1:] / c[:-1] - 1 + YLD[J['SPY']]
    e = np.r_[1, np.cumprod(1 + r)]; y = len(c) / 252
    return e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min(), r.mean() / r.std() * 252 ** .5
def alpha(out, a, b):
    t0, t1 = span(a, b); c = M['c'][t0:t1 + 1, J['SPY']]; m = c[1:] / c[:-1] - 1 + YLD[J['SPY']]; e = out[0]; r = e[1:] / e[:-1] - 1
    X = np.c_[np.ones(len(m)), m]; bt, *_ = np.linalg.lstsq(X, r, rcond=None); res = r - X @ bt
    se = np.sqrt(res.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0]); return bt[0] * 252, bt[1], bt[0] / se
def rnd(args):
    p, a, b, seed = args; rng = np.random.default_rng(seed)
    q = dict(p, thr=1e9); sc, sz = signals(q); sc = np.where(np.isnan(sc), np.nan, rng.random(sc.shape)); t0, t1 = span(a, b)
    o = sim(M['o'], M['c'], sc, exits(p), sz, t0, t1, p['maxpos'], p['maxhold'], p.get('take', np.nan), p.get('stop', np.nan), .0005, True, p.get('minfrac', .013), YLD)
    m = stats(*o, sc, t0, t1, dates); return m['win'], m['pf'], m['cagr'], m['avg']
if __name__ == '__main__':
    rows, _ = pickle.load(open('/tmp/claude-0/s/472803025735/scratchpad/bt/long/r3.pkl', 'rb'))
    with Pool(4) as pool:
        v = pool.map(b5, [r[0] for r in rows], chunksize=10)
        surv = [(r, m) for r, m in zip(rows, v) if m['pf'] > 1.1 and m['cagr'] > 0]
        print(f'{len(surv)} of {len(rows)} settings were also profitable in 2022-23')
        PA, PB = rows[0][0], max(surv, key=lambda x: x[0][2])[0][0]
        cont = {'A top win rate': PA, 'B survivor': PB, 'C current bot': CUR, 'D current, no SPY filter': dict(CUR, regime='none')}
        for k, p in cont.items(): print(k, '=', short(p))
        pickle.dump(cont, open('/tmp/claude-0/s/472803025735/scratchpad/bt/long/cont.pkl', 'wb'))
        for a, b in ((A, B), (FA, FB)):
            print(f'\n######## {a[:4]}-{b[:4]}', '(training years)' if b == B else '(FINAL EXAM, unseen)'); h = hold(a, b)
            print('  Holding SPY: %+.1f%%/yr, maxDD %.0f%%, Sharpe %.2f' % (100*h[0], 100*h[1], h[2]))
            for k, p in cont.items():
                m, o = run(p, a, b, raw=True); w = weak(o, 0); al = alpha(o, a, b); r = o[1][:, 3]
                bs = np.random.default_rng(0).choice(r, (4000, len(r))).mean(1)
                print(' ', k); print('    ', fmt(m))
                print('     bought while SPY < 50-day: %d trades, win %.1f%%, avg %+.2f%%, PF %.2f | avg trade 90%% range %+.2f%% to %+.2f%% | beyond-market return %+.1f%%/yr (t=%.1f, beta %.2f)' % (
                    w['n'], 100*w['win'], 100*w['avg'], w['pf'], 100*np.percentile(bs, 5), 100*np.percentile(bs, 95), 100*al[0], al[2], al[1]))
                print('     with double trading cost: %+.1f%%/yr' % (100*run(p, a, b, slip=.001)['cagr']))
                q = np.array(pool.map(rnd, [(p, a, b, s) for s in range(60)]))
                print('     random picks, same exits: win %.1f%%, PF %.2f, %+.1f%%/yr | strategy beats %d%% of them on profit' % (100*q[:, 0].mean(), q[:, 1].mean(), 100*q[:, 2].mean(), 100*(q[:, 2] < m['cagr']).mean()))
    print('\nBy period (win% / yearly return):')
    for k, p in cont.items():
        print(f'  {k:26s}', '  '.join('%s-%s %2.0f%%/%+5.1f%%' % (a[2:4], b[2:4], 100*m['win'], 100*m['cagr']) for (a, b) in SPLIT for m in [run(p, a, b)]))
    print('  Holding SPY               ', '  '.join('%s-%s     %+5.1f%%' % (a[2:4], b[2:4], 100*hold(a, b)[0]) for a, b in SPLIT))
