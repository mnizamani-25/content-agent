"""The locked exam (Jan 2024 to Dec 21, 2026), opened once, plus attempts to break the result. Rules were fixed before this ran:
main = the 70%-win-rate version, backup = the best risk-adjusted version."""
from strat import *
L = lambda k: pickle.load(open(f'/tmp/claude-0/s/472803025735/scratchpad/bt/stk/st{k}.pkl', 'rb'))
X = ('2024-01-02', '2026-12-21'); f = L('final'); W = f['W']; SC, E = screen_scores(W)
MAIN, ALT = f['rules']['best with win rate 70%+'], f['rules']['best risk-adjusted']
print('Screener:', W, '\nMain rule:', short(MAIN), '\nBackup  :', short(ALT))
print('\n=== LOCKED EXAM 2024-2026 ==='); R = {}
for n, p in (('main', MAIN), ('backup', ALT)):
    m, o = run(p, W, *X, sc=SC, raw=True); R[n] = (m, o); print(f'{n:7s}', fmt(m)); print('        by year', {str(k): f'{v*100:+.0f}%' for k, v in m['yr'].items()})
    c, w = random_control(p, E, *X, n=60); print(f"        random picks, same exits: median {np.median(c)*100:+.1f}%/yr (middle 80%: {np.quantile(c,.1)*100:+.1f} to {np.quantile(c,.9)*100:+.1f}), win {np.median(w)*100:.0f}% | beats {np.mean(m['cagr']>c)*100:.0f}% of random runs")
print('       ', spy(*X), '|', pool_hold(E, *X))
e = measure(combine(E, *W['screen'][:3], quality(E)), rankers(E).get(W['screen'][3], blends(E).get(W['screen'][3])), (fwd(5), np.nanmean(np.where(E, fwd(5), np.nan), 1)), *X); print(f"        screener edge {e['edge']*100:+.2f}% per pick over 5 days (t {e['t']:+.1f})")
print('\n=== ALL UNSEEN YEARS CHAINED (each round\'s 70% rule on its own unseen years, then the exam) ===')
g = {'main': 1., 'backup': 1.}; d = 0; ws = {'main': [0, 0], 'backup': [0, 0]}
for k, per in (('1', RND['1'][1]), ('2', RND['2'][1]), ('3', RND['3'][1]), ('final', X)):
    q = L(k); d += (span(*per)[1] - span(*per)[0] + 1) / 252
    for n, lab in (('main', 'best with win rate 70%+'), ('backup', 'best risk-adjusted')):
        m = run(q['rules'][lab], q['W'], *per); g[n] *= 1 + m['ret']; ws[n][0] += m['win'] * m['n']; ws[n][1] += m['n']
for n in g: print(f'{n}: {(g[n] ** (1 / d) - 1) * 100:+.1f}%/yr over {d:.0f} years, win {ws[n][0] / ws[n][1] * 100:.1f}% of {ws[n][1]} trades')
print(spy('2009-01-02', X[1]), '|', pool_hold(E, '2009-01-02', X[1]))
print('\n=== TRYING TO BREAK IT ===')
print('Only companies that were already giants in 2008 (removes hindsight in the stock list, not bankruptcies):')
for k, per in (('1', RND['1'][1]), ('2', RND['2'][1]), ('3', RND['3'][1]), ('final', X)):
    q = L(k); sc, eo = screen_scores(q['W'], isold, 'old'); m = run(q['rules']['best with win rate 70%+'], q['W'], *per, sc=sc); a = run(q['rules']['best risk-adjusted'], q['W'], *per, sc=sc)
    print(f"  {per[0][:4]}-{per[1][:4]}: main {m['cagr']*100:+.1f}%/yr win {m['win']*100:.0f}% DD {m['dd']*100:.0f}% | backup {a['cagr']*100:+.1f}%/yr win {a['win']*100:.0f}% | {spy(*per)} | {pool_hold(eo, *per)}")
print('Higher trading costs (exam):', ' | '.join(f"{s*100:.2f}%/side main {run(MAIN, W, *X, sc=SC, slip=s)['cagr']*100:+.1f} backup {run(ALT, W, *X, sc=SC, slip=s)['cagr']*100:+.1f}" for s in (.0005, .001, .002, .003)))
for n in R:
    tr = R[n][1][1]; by = {}
    for r in tr: by.setdefault(syms[int(r[0])], []).append(r[3])
    top = sorted(by, key=lambda s: -sum(by[s]))[:5]; s2 = SC.copy(); s2[:, [J[s] for s in top]] = np.nan; p = MAIN if n == 'main' else ALT
    print(f"{n}: best 5 stocks {[str(s) for s in top]}; without them {run(p, W, *X, sc=s2)['cagr']*100:+.1f}%/yr")
    wk = SPYC[tr[:, 1].astype(int) - 1] < SPY50[tr[:, 1].astype(int) - 1]; r = tr[wk, 3]; print(f'   bought while SPY was under its 50-day average: {len(r)} trades, win {(r>0).mean()*100:.0f}%, avg {r.mean()*100:+.2f}%')
j = 0; v = []
for sd in range(200): v.append(run(MAIN, W, *X, sc=np.where(np.random.default_rng(sd).random((T, S)) < .8, SC, np.nan))['cagr'])
print(f'Luck check, 200 reruns each skipping a random 20% of signals (exam, main): middle 80% {np.quantile(v,.1)*100:+.1f} to {np.quantile(v,.9)*100:+.1f}%/yr, median {np.median(v)*100:+.1f}')
