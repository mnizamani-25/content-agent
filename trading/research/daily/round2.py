from search import *
from collections import Counter
import random
A, B, VA, VB = '2009-01-02', '2018-12-31', '2019-01-02', '2021-12-31'
BL = [('2009-01-02', '2012-12-31'), ('2013-01-02', '2015-12-31'), ('2016-01-04', '2018-12-31')]
def job(p): return blocks(p, BL), run(p, VA, VB, raw=True)
if __name__ == '__main__':
    random.seed(1); nan = np.nan
    regs = [dict(regime='none', trend=t) for t in ('none', '200', '50>200', '50+200')] + \
           [dict(regime='adapt', trend=t, weak_trend=wt, weak_thr=w, weak_size=z) for t in ('50+200', '50>200') for wt in ('none', '200', '50>200') for w in (5, 10, 20) for z in (.5, 1)]
    allsig = [dict(ind=i, thr=t, uni=u, rank=rk, **r) for i in ('rsi2', 'rsi3', 'ibs', 'crsi', 'rsi2+ibs') for t in (10, 20, 30, 40)
              for u in ('eq', 'eq+inv', 'base', 'all') for rk in ('osc', 'vol', 'lowvol', 'mom') for r in regs]
    sigs = random.sample(allsig, 1500)
    exg = dict(exit=['none', 'rsi50', 'rsi70', 'sma5', 'ibs'], maxhold=[5, 10, 20], take=[nan, 0.01, 0.02], stop=[nan], maxpos=[4], mincand=0.80)
    print('Current bot, train ', fmt(run(CUR, A, B))); print('Current bot, unseen', fmt(run(CUR, VA, VB)))
    res = search(sigs, exg, A, B)
    ok = [r for r in res if good(r[1], pf=1.15, dd=-.25, posyr=.7)]
    print(len(ok), 'pass the first bar; checking each training sub-period')
    ok = sorted(ok, key=lambda r: -r[1]['pf'])[:1500]
    with Pool(4) as pool: J2 = pool.map(job, [r[0] for r in ok], chunksize=20)
    rows = [(p, m, b, v[0], weak(v[1], 0)) for (p, m), (b, v) in zip(ok, J2) if min(x['pf'] for x in b) > 1.05]
    print(len(rows), 'were profitable in all three training sub-periods')
    for name, k in (('highest win rate', lambda r: -min(x['win'] for x in r[2])), ('best worst-period profit factor', lambda r: -min(x['pf'] for x in r[2]))):
        top = sorted(rows, key=k)[:100]
        print('\n==', name)
        for ax in ('ind', 'thr', 'trend', 'uni', 'regime', 'rank', 'exit', 'maxhold', 'take', 'weak_thr', 'weak_trend', 'weak_size'):
            print('   ', ax, Counter(str(r[0].get(ax)) for r in top).most_common(4))
        f = lambda i, q: np.mean([r[i][q] for r in top])
        print('   top-100 average: train win %.1f%% PF %.2f CAGR %.1f%% -> UNSEEN win %.1f%% PF %.2f CAGR %.1f%% DD %.0f%%, profitable %d%% | weak-SPY trades unseen: win %.1f%% avg %+.2f%%' % (
            100*f(1,'win'), f(1,'pf'), 100*f(1,'cagr'), 100*f(3,'win'), f(3,'pf'), 100*f(3,'cagr'), 100*f(3,'dd'), 100*np.mean([r[3]['cagr'] > 0 for r in top]), 100*f(4,'win'), 100*f(4,'avg')))
        for r in top[:3]:
            print('  *', short(r[0])); print('     train ', fmt(r[1])); print('     UNSEEN', fmt(r[3]))
    pickle.dump(rows, open('/tmp/claude-0/s/472803025735/scratchpad/bt/long/r2.pkl', 'wb'))
