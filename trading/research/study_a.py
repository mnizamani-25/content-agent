"""A: current rules over 5 years, by year. B: regime filters using SPY / Bitcoin / dollar.
C: same rules run on Bitcoin and currencies (does the 'skill' transfer?)."""
import sys; sys.path.insert(0, '/tmp/claude-0/s/472803025735/scratchpad/bt')
import bt2
from bt2 import *
from multiprocessing import Pool

ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
        "SMH", "GLD", "SLV", "TLT", "IEF", "HYG", "EEM", "EFA", "IBIT", "ARKK", "KRE", "XBI", "XHB", "ITB", "USO"]
BTC = ["GBTC", "BITO", "IBIT"]
FX = ["UUP", "FXE", "FXY", "FXB", "FXA", "FXC"]
YEARS = [('2022-01-03', '2022-12-30'), ('2023-01-03', '2023-12-29'), ('2024-01-02', '2024-12-31'),
         ('2025-01-02', '2025-12-31'), ('2026-01-02', '2026-12-18')]
ALL = ('2022-01-03', '2026-12-18')

ETF_RULE = dict(kind='pullback', slip=0.0005, rsi_in=10, exit='rsi', maxhold=10, maxpos=3, trend50=True)
SC_RULE = dict(kind='breakout', slip=0.003, minpx=3, lookback=50, rvol=1.5, exit='sma20', stop=0.15, target=0.15, maxpos=3)

REGIMES = {
    'none': [],
    'SPY>50d': [('SPY', 50, 'above')],
    'BTC>50d': [('GBTC', 50, 'above')],
    'dollar<50d': [('UUP', 50, 'below')],
    'SPY>50d + BTC>50d': [('SPY', 50, 'above'), ('GBTC', 50, 'above')],
    'SPY>50d + dollar<50d': [('SPY', 50, 'above'), ('UUP', 50, 'below')],
    'SPY>200d': [('SPY', 200, 'above')],
}

U = {}


def init():
    etf6 = load('etf6', min_bars=0)
    bt2.REF = etf6
    U['etf'] = {s: x for s, x in etf6.items() if s in ETFS and len(x['d']) >= 260}
    U['btc'] = {s: x for s, x in etf6.items() if s in BTC and len(x['d']) >= 260}
    U['fx'] = {s: x for s, x in etf6.items() if s in FX}
    U['small'] = load('small6')


def job(args):
    uni, rule, reg, per = args
    p = dict(rule); p['regime'] = REGIMES[reg]
    return args, run(U[uni], *per, p)


if __name__ == '__main__':
    init()
    print('Benchmarks (buy & hold):')
    for s in ('SPY', 'IWM', 'IWC', 'GBTC', 'UUP'):
        row = [f"{s:5s}"]
        for per in YEARS + [ALL]:
            r, dd = buyhold(bt2.REF[s], *per); row.append(f"{r*100:7.1f}%")
        print('  ', ' '.join(row), ' (2022, 2023, 2024, 2025, 2026, all 5 yrs)')
    # survivorship check: average buy-and-hold of our small-cap list vs IWM
    rs = []
    for s, x in U['small'].items():
        if x['d'][0] <= '2022-01-03':
            rs.append(buyhold(x, *ALL)[0])
    print(f"   small-cap list: {len(rs)} stocks existing since 2022, median 5-yr return {np.median(rs)*100:.1f}%, mean {np.mean(rs)*100:.1f}%")

    jobs = []
    for uni, rule in (('etf', ETF_RULE), ('small', SC_RULE)):
        for reg in REGIMES:
            for per in YEARS + [ALL]:
                jobs.append((uni, 'R', reg, per))
    for uni in ('btc', 'fx'):
        for rn in ('ETF', 'SC'):
            for per in [ALL]:
                jobs.append((uni, rn, 'none', per))
    rules = {'R': None, 'ETF': ETF_RULE, 'SC': SC_RULE}

    def fix(j):
        uni, rn, reg, per = j
        rule = rules[rn] if rn != 'R' else (ETF_RULE if uni == 'etf' else SC_RULE)
        if uni in ('btc', 'fx'):
            rule = dict(rule, slip=0.001 if uni == 'btc' else 0.0005, minpx=0)
        return (uni, rule, reg, per)
    with Pool(4, initializer=init) as pool:
        res = pool.map(job, [fix(j) for j in jobs])
    out = {}
    for (j, (args, r)) in zip(jobs, res):
        out[j] = r
    for uni in ('etf', 'small'):
        print(f'\n===== {uni.upper()} strategy, regime filters (each year, then all 5 years) =====')
        for reg in REGIMES:
            print(f' [{reg}]')
            for per in YEARS + [ALL]:
                r = out[(uni, 'R', reg, per)]
                lab = per[0][:4] if per != ALL else 'ALL '
                print(f'   {lab}  {fmt(r)}')
    print('\n===== Cross-market: same rules on Bitcoin funds and currency funds, 2022-2026 =====')
    for uni in ('btc', 'fx'):
        for rn in ('ETF', 'SC'):
            r = out[(uni, rn, 'none', ALL)]
            print(f'   {uni:4s} with {"dip-buy" if rn=="ETF" else "breakout"} rules: {fmt(r)}')
