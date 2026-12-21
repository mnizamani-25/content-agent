import itertools, sys
sys.path.insert(0, '/tmp/claude-0/s/472803025735/scratchpad/bt')
from bt import *

TRAIN = ('2025-06-20', '2026-06-19')
TEST = ('2026-06-22', '2026-12-18')
FULL = ('2025-06-20', '2026-12-18')


def grid(base, **axes):
    keys = list(axes)
    for vals in itertools.product(*axes.values()):
        p = dict(base); p.update(zip(keys, vals)); yield p


def fmt(r):
    return f"trades {r['trades']:3d}  win {r['win']*100:5.1f}%  avgW {r['avg_win']*100:5.2f}%  avgL {r['avg_loss']*100:6.2f}%  ret {r['ret']*100:6.1f}%  maxDD {r['dd']*100:6.1f}%  ${r['final']:.2f}"


def search(name, u, configs, min_trades):
    rows = []
    for p in configs:
        r = run(u, *TRAIN, p)
        if r['trades'] >= min_trades:
            rows.append((r, p))
    print(f'\n===== {name}: {len(rows)} configs tested on TRAIN {TRAIN} =====')
    base = rows[0]
    # rank by win rate but only among configs that made money in training
    good = [x for x in rows if x[0]['ret'] > 0]
    by_win = sorted(good, key=lambda x: (x[0]['win'], x[0]['ret']), reverse=True)[:5]
    by_ret = sorted(rows, key=lambda x: x[0]['ret'], reverse=True)[:3]
    for label, lst in (('top by win rate (profitable only)', by_win), ('top by return', by_ret)):
        print(' --', label)
        for r, p in lst:
            t = run(u, *TEST, p)
            print('   ', {k: v for k, v in p.items() if k not in ('slip',)})
            print('      TRAIN', fmt(r)); print('      TEST ', fmt(t))
    return by_win, by_ret


if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'etf':
        u = prep(load('etf'))
        for per in (TRAIN, TEST, FULL):
            print('SPY buy&hold', per, '%.1f%% ret, %.1f%% maxDD' % tuple(100 * v for v in buyhold(u, 'SPY', *per)))
        cfgs = list(grid(dict(kind='pullback', slip=0.0005), rsi_in=[5, 10, 15, 25], exit=['sma5', 'rsi', 'profit'],
                         maxhold=[5, 10, 20], stop=[None, 0.05, 0.08], maxpos=[2, 3], trend50=[False, True]))
        search('ETF pullback', u, cfgs, 15)
        cfgs = list(grid(dict(kind='momentum', slip=0.0005), maxpos=[1, 2, 3, 5], stop=[None, 0.08]))
        search('ETF momentum rotation', u, cfgs, 5)
    else:
        u = prep(load('small'))
        print('universe', len(u), 'IWM-like benchmark not in set')
        cfgs = list(grid(dict(kind='pullback', slip=0.003, minpx=3), rsi_in=[3, 5, 10, 15], exit=['sma5', 'rsi', 'profit'],
                         maxhold=[5, 10], stop=[None, 0.08, 0.12], maxpos=[3, 5], trend50=[False, True]))
        search('SMALL pullback', u, cfgs, 20)
        cfgs = list(grid(dict(kind='breakout', slip=0.003, minpx=3), lookback=[20, 50], rvol=[1.5, 2, 3],
                         exit=['sma20', 'sma50'], stop=[0.08, 0.15], trail=[None, 0.15], target=[None, 0.15, 0.3], maxpos=[3, 5]))
        search('SMALL breakout', u, cfgs, 15)
