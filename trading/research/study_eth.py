import json, sys
sys.path.insert(0, '/home/user/content-agent')
import numpy as np
from trading import engine
from trading.daily import read_bars
D = '/tmp/claude-0/s/472803025735/scratchpad/bt/data/'
etf = json.load(open(D + 'etf6.json'))
cr = read_bars([D + 'crypto_raw.json'])
cr = {s: [r for r in rows if r[4] > 0 and r[1] > 0] for s, rows in cr.items()}
allb = {**etf, **cr}
BASE = list(engine.UNIVERSE)

def run(extra, start, slip=0.0005):
    engine.UNIVERSE[:] = BASE + extra
    u = engine.prepare({s: allb[s] for s in set(BASE + extra + ['SPY']) if s in allb})
    st = engine.simulate(u, start, 75.0, dict(engine.RULES, slip=slip))
    t = st['trades']; w = [x for x in t if x['ret'] > 0]
    ex = [x for x in t if x['symbol'] in extra]
    exw = [x for x in ex if x['ret'] > 0]
    peak, dd, eq = 0, 0, None
    return dict(final=st['equity'], ret=st['equity'] / 75 - 1, n=len(t), win=len(w) / max(1, len(t)),
                n_extra=len(ex), win_extra=len(exw) / max(1, len(ex)),
                avg_extra=np.mean([x['ret'] for x in ex]) if ex else 0.0)

def fmt(name, r):
    print(f"{name:38s} ${r['final']:6.2f} {r['ret']*100:+6.1f}%  trades {r['n']:3d} win {r['win']*100:4.1f}% | added-fund trades {r['n_extra']:2d} win {r['win_extra']*100:5.1f}% avg {r['avg_extra']*100:+5.2f}%")

for start, label in (('2022-01-03', '5 yrs 2022-2026'), ('2023-01-03', '4 yrs 2023-2026'), ('2025-06-02', 'ETHA era (after 200-day warmup)')):
    print('==', label)
    fmt('current list', run([], start))
    if start < '2025':
        fmt('+ ETHE (Ethereum fund, longest history)', run(['ETHE'], start))
        fmt('+ ETHE + GSOL (Solana trust)', run(['ETHE', 'GSOL'], start))
    else:
        fmt('+ ETHA', run(['ETHA'], start))
        fmt('+ ETHA + GSOL', run(['ETHA', 'GSOL'], start))
        fmt('+ ETHA + SSK', run(['ETHA', 'SSK'], start))
engine.UNIVERSE[:] = BASE
