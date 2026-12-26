"""Walk-forward 'relearning': every 6 months, pick the best settings using only the past
N months, trade the next 6 months with them, carry the money forward. Nothing is tuned on
the months it is scored on."""
import sys; sys.path.insert(0, '/tmp/claude-0/s/472803025735/scratchpad/bt')
import bt2
from bt2 import *
from study_a import ETFS, REGIMES, U, init
from multiprocessing import Pool

WINDOWS = [('2022-01-03', '2022-06-30'), ('2022-07-01', '2022-12-30'), ('2023-01-03', '2023-06-30'),
           ('2023-07-03', '2023-12-29'), ('2024-01-02', '2024-06-28'), ('2024-07-01', '2024-12-31'),
           ('2025-01-02', '2025-06-30'), ('2025-07-01', '2025-12-31'), ('2026-01-02', '2026-06-30'),
           ('2026-07-01', '2026-12-18')]


def back(d, months):
    y, m = int(d[:4]), int(d[5:7]) - months
    while m <= 0:
        m += 12; y -= 1
    return f'{y:04d}-{m:02d}-01'


REG_CHOICES = ['none', 'SPY>50d', 'BTC>50d', 'dollar<50d', 'SPY>50d + dollar<50d']


def configs(kind):
    if kind == 'etf':
        return list(grid(dict(kind='pullback', slip=0.0005, trend50=True), rsi_in=[5, 10, 15], exit=['rsi', 'sma5'],
                         maxhold=[5, 10], maxpos=[2, 3], reg=REG_CHOICES))
    if kind == 'etf+btc':
        return [dict(p, uni='etf+btc') for p in configs('etf')]
    # small caps: breakout AND dip-buy families, plus market filters
    b = list(grid(dict(kind='breakout', slip=0.003, minpx=3, exit='sma20'), lookback=[20, 50], rvol=[1.5, 2.5],
                  stop=[0.08, 0.15], target=[None, 0.15, 0.3], maxpos=[3], reg=REG_CHOICES))
    pb = list(grid(dict(kind='pullback', slip=0.003, minpx=3, trend50=True), rsi_in=[3, 10], exit=['rsi', 'sma5'],
                   maxhold=[5, 10], stop=[None, 0.12], maxpos=[3], reg=REG_CHOICES))
    return b + pb


def init2():
    init(); U['etf+btc'] = dict(U['etf']); U['etf+btc']['GBTC'] = bt2.REF['GBTC']


def score(r, objective):
    if r['trades'] < 8:
        return -9
    if objective == 'win':
        return r['win'] if r['ret'] > 0 else -1 + r['ret']
    if objective == 'ret':
        return r['ret']
    # risk-adjusted: return per unit of drawdown
    return r['ret'] / max(0.05, -r['dd'])


def eval_cfg(args):
    uni, p, start, end = args
    q = dict(p); q['regime'] = REGIMES[q.pop('reg')]; q.pop('uni', None)
    return run(U[uni], start, end, q)


def walk(pool, uni, kind, train_months, objective):
    cfgs = configs(kind)
    state, log, alltr, eqs = None, [], [], []
    for (ws, we) in WINDOWS:
        ts = back(ws, train_months)
        res = pool.map(eval_cfg, [(uni, p, ts, ws) for p in cfgs])
        best = max(range(len(cfgs)), key=lambda k: score(res[k], objective))
        p = dict(cfgs[best]); q = dict(p); q['regime'] = REGIMES[q.pop('reg')]
        if state is None:
            state = dict(cash=75.0, pos={}, pending=[], pexit=set())
        r = run(U[uni], ws, we, q, state=state)
        log.append((ws, p, r)); alltr += r['rets']; eqs.append(r['eq'])
    eq = np.concatenate(eqs)
    wins = [x for x in alltr if x > 0]
    return dict(final=eq[-1], ret=eq[-1] / 75 - 1, dd=(eq / np.maximum.accumulate(eq) - 1).min(),
                trades=len(alltr), win=len(wins) / max(1, len(alltr)), log=log)


if __name__ == '__main__':
    init2()
    with Pool(4, initializer=init2) as pool:
        for uni, kind in (('etf', 'etf'), ('etf+btc', 'etf'), ('small', 'small')):
            for tm in (12, 24):
                for obj in ('win', 'riskadj'):
                    w = walk(pool, uni, kind, tm, obj)
                    print(f"\n### {uni:8s} learn-from={tm}mo  pick-by={obj:7s} -> $75 -> ${w['final']:.2f} "
                          f"({w['ret']*100:+.1f}%)  win {w['win']*100:.1f}%  trades {w['trades']}  maxDD {w['dd']*100:.1f}%")
                    for ws, p, r in w['log']:
                        short = {k: v for k, v in p.items() if k not in ('slip', 'kind', 'minpx', 'trend50')}
                        print(f"   {ws[:7]} {p['kind'][:5]} {short}  -> win {r['win']*100:5.1f}% ret {r['ret']*100:6.1f}%")
