"""Rules frozen, new stocks. Runs each round's rule on its own unseen years using a stock list the tuning never saw (STOCK_BARS picks the list)."""
from strat import *
L = lambda k: pickle.load(open(f'/tmp/claude-0/s/472803025735/scratchpad/bt/stk/st{k}.pkl', 'rb'))
PER = (('1', ('2009-06-01', '2013-12-31')), ('2', RND['2'][1]), ('3', RND['3'][1]), ('final', ('2024-01-02', '2026-12-21')))
print(f'{len(syms) - 1} stocks'); g = {'main': 1., 'backup': 1.}; w = {'main': [0, 0], 'backup': [0, 0]}; yrs = 0; sp = 1.; ph = 1.; rd = 1.
for k, per in PER:
    q = L(k); sc, E = screen_scores(q['W']); t0, t1 = span(*per); yrs += (t1 - t0 + 1) / 252; row = []
    for n, lab in (('main', 'best with win rate 70%+'), ('backup', 'best risk-adjusted')):
        m = run(q['rules'][lab], q['W'], *per, sc=sc); g[n] *= 1 + m['ret']; w[n][0] += m['win'] * m['n']; w[n][1] += m['n']; row.append(f"{n} {m['cagr']*100:+.1f}%/yr win {m['win']*100:.0f}% DD {m['dd']*100:.0f}%")
        if n == 'main': c, _ = random_control(q['rules'][lab], E, *per, n=30); row.append(f"(random picks {np.median(c)*100:+.1f}, beats {np.mean(m['cagr']>c)*100:.0f}%)"); rd *= (1 + np.median(c)) ** ((t1 - t0 + 1) / 252)
    sp *= SPYC[t1] / SPYC[t0 - 1]; r = np.where(E[t0 - 1:t1], M['ret1'][t0:t1 + 1], np.nan); ph *= np.prod(1 + np.nan_to_num(np.nanmean(r, 1))); print(' ', per[0][:4], per[1][:4], ' | '.join(row), '|', spy(*per), '|', pool_hold(E, *per))
print('  CHAINED', ' | '.join(f"{n} {(g[n] ** (1 / yrs) - 1) * 100:+.1f}%/yr, win {w[n][0] / w[n][1] * 100:.1f}% of {w[n][1]}" for n in g), f"| random picks {(rd ** (1 / yrs) - 1) * 100:+.1f} | SPY price only {(sp ** (1 / yrs) - 1) * 100:+.1f} | pool held {(ph ** (1 / yrs) - 1) * 100:+.1f}")
