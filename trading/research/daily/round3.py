from search import *
from collections import Counter
import random
A, B, VA, VB = '2009-01-02', '2021-12-31', '2022-01-03', '2023-12-29'
BL = [('2009-01-02', '2012-12-31'), ('2013-01-02', '2015-12-31'), ('2016-01-04', '2018-12-31'), ('2019-01-02', '2021-12-31')]
SHOW = ('ind', 'thr', 'trend', 'uni', 'regime', 'rank', 'exit', 'maxhold', 'take', 'stop', 'maxpos', 'weak_thr', 'weak_trend', 'weak_size', 'guard', 'vsize')
def bjob(p): return blocks(p, BL)
def vjob(p): return run(p, VA, VB, raw=True)
if __name__ == '__main__':
    random.seed(2); nan = np.nan
    regs = [dict(regime='none', trend=t) for t in ('50>200', '50>200+200')] * 3 + \
           [dict(regime='adapt', trend='50>200', weak_trend=wt, weak_thr=w, weak_size=z) for wt in ('none', '200', '50>200') for w in (10, 20) for z in (.5, 1)]
    allsig = [dict(ind=i, thr=t, uni=u, rank=rk, guard=g, vsize=v, **r) for i in ('rsi2', 'rsi3', 'ibs', 'crsi') for t in (30, 40, 50)
              for u in ('eq', 'eq+inv', 'nocom', 'nocom+inv', 'base') for rk in ('osc', 'mom', 'lowvol') for g in ('none', 'vol30', 'vol40') for v in (0, 1) for r in regs]
    sigs = random.sample(allsig, 700)
    G = dict(maxhold=[10, 15, 20, 30], take=[0.005, 0.01, 0.015, 0.02], stop=[nan, 0.06, 0.10])
    exg = dict(exit=['none', 'rsi70'], maxhold=G['maxhold'], take=G['take'], stop=G['stop'], maxpos=[3, 5], mincand=0.80)
    print('Current bot, train ', fmt(run(CUR, A, B))); print('Current bot, unseen', fmt(run(CUR, VA, VB)))
    res = search(sigs, exg, A, B)
    ok = [r for r in smooth(res, G) if good(r[1], pf=1.2, dd=-.25, posyr=.75, cagr=.05)]
    print(len(ok), 'pass the first bar')
    ok = sorted(ok, key=lambda r: -r[2])[:3000]
    with Pool(4) as pool:
        bl = pool.map(bjob, [r[0] for r in ok], chunksize=30)
        rows = [(r[0], r[1], r[2], r[3], b) for r, b in zip(ok, bl) if min(x['pf'] for x in b) > 1.1]
        print(len(rows), 'of the best 3000 were profitable in all four training sub-periods')
        # rule set before looking at 2022-23: highest neighbour-averaged win rate among these
        rows.sort(key=lambda r: -r[2]); top = rows[:100]
        v = pool.map(vjob, [r[0] for r in top], chunksize=5)
    w = [weak(x[1], 0) for x in v]; v = [x[0] for x in v]
    for ax in SHOW: print('   ', ax, Counter(str(r[0].get(ax)) for r in top).most_common(4))
    print('   top-100 average: train win %.1f%% PF %.2f CAGR %.1f%% DD %.0f%% -> UNSEEN win %.1f%% PF %.2f CAGR %.1f%% DD %.0f%%, profitable %d%% | weak-SPY trades unseen: win %.1f%% avg %+.2f%%' % (
        100*np.mean([r[1]['win'] for r in top]), np.mean([r[1]['pf'] for r in top]), 100*np.mean([r[1]['cagr'] for r in top]), 100*np.mean([r[1]['dd'] for r in top]),
        100*np.mean([m['win'] for m in v]), np.mean([m['pf'] for m in v]), 100*np.mean([m['cagr'] for m in v]), 100*np.mean([m['dd'] for m in v]), 100*np.mean([m['cagr'] > 0 for m in v]),
        100*np.mean([x['win'] for x in w]), 100*np.mean([x['avg'] for x in w])))
    for r, m in list(zip(top, v))[:4]:
        print('  *', short(r[0]), '| neighbours win %.1f%% PF %.2f' % (100*r[2], r[3])); print('     train ', fmt(r[1]))
        print('     sub-periods win', [round(100*x['win']) for x in r[4]], 'PF', [round(x['pf'], 2) for x in r[4]]); print('     UNSEEN', fmt(m))
    pickle.dump((rows, v), open('/tmp/claude-0/s/472803025735/scratchpad/bt/long/r3.pkl', 'wb'))
