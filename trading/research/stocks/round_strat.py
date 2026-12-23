"""Three strategy rounds, each on that round's own screener and the same training years. Usage: round_strat.py 1|2|3|final [seconds-friendly]"""
from strat import *
GR = {'1': dict(exit=['none', 'rsi50', 'rsi70', 'rsi90', 'sma5', 'sma20', 'up', 'ibs', 'macd', 'fib_back_to_high'], maxhold=[5, 10, 20, 40], take=[np.nan, .02, .05, .10], stop=[np.nan, .08, .15], maxpos=[3, 5], guard=['none'], vsize=[0]),
      '2': dict(exit=['none', 'rsi70', 'rsi90', 'sma5', 'sma20', 'ibs', 'macd'], maxhold=[5, 10, 20, 40], take=[np.nan, .03, .06, .10], stop=[np.nan, .10, .15], maxpos=[3, 5], guard=['none', 'spy200', 'vol30'], vsize=[0]),
      '3': dict(exit=['none', 'rsi70', 'rsi90', 'sma5', 'sma20', 'macd'], maxhold=[5, 10, 20, 40], take=[np.nan, .03, .06, .10], stop=[np.nan, .10, .15], maxpos=[3, 5], guard=['none', 'spy200', 'vol30'], vsize=[0, .02])}
GR['final'] = GR['3']
def one(a):
    p, k = a; t = RND[k]; m, out = run(p, W, *t[0], sc=SC, raw=True); r = {x: m[x] for x in ('win', 'pf', 'cagr', 'dd', 'tpy', 'avg', 'yr')}
    dr = np.diff(out[0], prepend=1.0) / np.r_[1.0, out[0][:-1]]; o = span(*t[0])[0]; sh = lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0
    r['worst'] = min(sh(dr[span(*b)[0] - o:span(*b)[1] - o + 1]) for b in t[2]); r['sharpe'] = .5 * sh(dr) + .5 * r['worst']   # reward the whole period and its WORST block equally
    return p, r
def ok(m, minwin):
    y = list(m['yr'].values()); return m['win'] >= minwin and m['pf'] >= 1.1 and m['cagr'] > .03 and np.mean([v > 0 for v in y]) >= .6 and m['tpy'] >= 40
if __name__ == '__main__':
    k = sys.argv[1]; W = pickle.load(open(f'/tmp/claude-0/s/472803025735/scratchpad/bt/stk/scr{k}.pkl', 'rb')); TRN, TST, B = RND[k]
    SC, E = screen_scores(W); print('Screener:', W); g = GR[k]; ps = [dict(zip(g, v)) for v in itertools.product(*g.values())]; tm = time.time()
    with Pool(4) as P: res = P.map(one, [(p, k) for p in ps], chunksize=20)
    d = {tuple(str(p[x]) for x in AX): m for p, m in res}; tab = []
    for p, m in res:
        n = []
        for x, vals in g.items():
            i = [str(v) for v in vals].index(str(p[x]))
            for j in (i - 1, i + 1):
                if x not in ('exit', 'guard') and 0 <= j < len(vals): n.append(d[tuple(str(dict(p, **{x: vals[j]})[y]) for y in AX)]['sharpe'])
        tab.append((.5 * m['sharpe'] + .5 * np.mean(n), p, m))
    print(f'{len(res)} rule sets on {TRN[0][:4]}-{TRN[1][:4]} ({time.time()-tm:.0f}s); {sum(m["cagr"]>0 for _,m in res)/len(res)*100:.0f}% made money. ', spy(*TRN), '|', pool_hold(E, *TRN))
    keep = {}
    for lab, mw in (('best risk-adjusted', 0), ('best with win rate 60%+', .6), ('best with win rate 70%+', .7)):
        c = sorted([x for x in tab if ok(x[2], mw)], key=lambda z: -z[0]); print(f'\n{lab}: {len(c)} qualify')
        good = [x for x in c[:40] if all(run(x[1], W, *b, sc=SC)['cagr'] > 0 for b in B)]
        if not good: print('  none was profitable in every training block'); continue
        s, p, m = good[0]; keep[lab] = p; print('  rule:', short(p)); print('  trained:', fmt(run(p, W, *TRN, sc=SC)))
        if TST:
            print('  UNSEEN :', fmt(run(p, W, *TST, sc=SC))); rc, rw = random_control(p, E, *TST); me = run(p, W, *TST, sc=SC)['cagr']
            print(f'  random picks, same exits: {np.median(rc)*100:+.1f}%/yr (middle 80%: {np.quantile(rc,.1)*100:+.1f} to {np.quantile(rc,.9)*100:+.1f}), win {np.median(rw)*100:.0f}% | screener beats {np.mean(me>rc)*100:.0f}% of random runs')
            print('  top 10 on unseen years: median', f"{np.median([run(x[1], W, *TST, sc=SC)['cagr'] for x in good[:10]])*100:+.1f}%/yr")
    if TST: print('\nUnseen years:', spy(*TST), '|', pool_hold(E, *TST))
    pickle.dump(dict(W=W, rules=keep), open(f'/tmp/claude-0/s/472803025735/scratchpad/bt/stk/st{k}.pkl', 'wb'))
