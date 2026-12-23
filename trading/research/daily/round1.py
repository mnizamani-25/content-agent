from search import *
from collections import Counter
A, B, VA, VB = '2009-01-02', '2015-12-31', '2016-01-04', '2018-12-31'
if __name__ == '__main__':
    G = dict(thr=[5, 10, 20, 30, 40], maxhold=[2, 3, 5, 10, 20], take=[np.nan, 0.0, 0.005, 0.01, 0.02], stop=[np.nan, 0.05, 0.08])
    sigs = [dict(ind=i, thr=t, trend=tr, uni=u, regime=rg, rank=rk) for i in ('rsi2', 'rsi3', 'ibs', 'crsi', 'dd3', 'z20', 'rsi2+ibs') for t in G['thr']
            for tr in ('none', '200', '50+200', '50>200') for u in ('base', 'base+inv', 'all') for rg in ('none', 'spy200') for rk in ('osc', 'vol')]
    import random; random.seed(0); sigs = random.sample(sigs, 700)
    exg = dict(exit=['none', 'rsi50', 'rsi70', 'sma5', 'up', 'ibs'], maxhold=G['maxhold'], take=G['take'], stop=G['stop'], maxpos=[3, 5], mincand=0.0)
    print('Current bot, train', fmt(run(CUR, A, B))); print('Current bot, unseen', fmt(run(CUR, VA, VB)))
    exg['mincand'] = 0.80
    res = search(sigs, exg, A, B)
    pickle.dump(res, open('/tmp/claude-0/s/472803025735/scratchpad/bt/long/r1.pkl', 'wb'))
    ok = [r for r in smooth(res, G) if good(r[1])]
    print(len(ok), 'pass the quality bar in training')
    for name, k in (('highest win rate', lambda r: -r[2]), ('highest profit factor', lambda r: -r[3]), ('highest Sharpe', lambda r: -r[1]['sharpe'])):
        top = sorted(ok, key=k)[:200]
        print('\n==', name, '| common settings in top 200:')
        for ax in ('ind', 'thr', 'trend', 'uni', 'regime', 'rank', 'exit', 'maxhold', 'take', 'stop', 'maxpos'):
            print('   ', ax, Counter(str(r[0][ax]) for r in top).most_common(4))
        v = [run(r[0], VA, VB) for r in top]
        print('   top-200 average: train win %.1f%% PF %.2f CAGR %.1f%%  ->  UNSEEN win %.1f%% PF %.2f CAGR %.1f%%, profitable %d%%' % (
            100*np.mean([r[1]['win'] for r in top]), np.mean([r[1]['pf'] for r in top]), 100*np.mean([r[1]['cagr'] for r in top]),
            100*np.mean([m['win'] for m in v]), np.mean([m['pf'] for m in v]), 100*np.mean([m['cagr'] for m in v]), 100*np.mean([m['cagr'] > 0 for m in v])))
        for r, m in list(zip(top, v))[:3]:
            print('  *', short(r[0])); print('     train ', fmt(r[1])); print('     UNSEEN', fmt(m))
