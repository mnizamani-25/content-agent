"""Independent re-run of the winning strategy from raw bars (plain Python, no shared simulator),
plus how active it is, how much is luck, and what it would do now."""
import json, pickle
from strat import *
P = pickle.load(open('/tmp/claude-0/s/472803025735/scratchpad/bt/long/cont.pkl', 'rb'))['A top win rate']
assert (P['ind'], P['thr'], P['trend'], P['uni'], P['regime'], P['rank'], P['maxhold'], P['take'], P['stop'], P['maxpos'], P['guard'], P['vsize']) == ('ibs', 50, '50>200', 'eq', 'none', 'mom', 30, .005, .10, 3, 'none', 1)
raw = json.load(open(DATA)); raw['EEM'] = [r for r in raw['EEM'] if r[0] >= '2008-01-18']
F = {}
for s in EQ:
    r = raw[s]; c = [x[4] for x in r]
    for i, x in enumerate(r):
        if i < 200: F[s, x[0]] = dict(o=x[1], c=x[4], ok=False); continue
        q = [c[k]/c[k-1]-1 for k in range(i-19, i+1)]; m = sum(q)/20; v = (sum((z-m)**2 for z in q)/20)**.5
        F[s, x[0]] = dict(o=x[1], c=x[4], ok=True, ibs=(x[4]-x[3])/(x[2]-x[3]) if x[2] > x[3] else .5, a50=sum(c[i-49:i+1])/50, a200=sum(c[i-199:i+1])/200, size=min(1, max(.4, .012/v)))
def picks(d):
    out = []
    for s in EQ:
        f = F.get((s, d))
        if f and f['ok'] and f['a50'] > f['a200'] and f['ibs'] < .50: out.append((f['c']/f['a200'], s))
    return [s for _, s in sorted(out, reverse=True)]
def go(a, b):
    D = [d for d in dates if a <= d <= b]; cash, uns, pos, tr, sell, prev = 1., 0., {}, [], set(), None; eq = []; log = {}
    for d in D:
        cash += uns; uns = 0; tot = cash + sum(q['sh']*q['last'] for q in pos.values()); acts = []
        for s in [s for s in sell if (s, d) in F]:
            q = pos.pop(s); px = F[s, d]['o']*.9995; uns += q['sh']*px; tr.append((s, q['d'], d, px/q['px']-1)); acts.append('sell '+s)
        for s in (picks(prev) if prev else []):
            if len(pos) >= 3: break
            if s in pos or (s, d) not in F: continue
            want = tot/3*F[s, prev]['size']; a_ = min(cash, want)
            if a_ < .5*want*.999: break
            px = F[s, d]['o']*1.0005; pos[s] = dict(sh=a_/px, px=px, d=d, n=0, last=F[s, d]['o']); cash -= a_; acts.append('buy '+s)
        sell = set()
        for s, q in pos.items():
            q['n'] += 1
            if (s, d) in F:
                q['last'] = F[s, d]['c']; g = q['last']/q['px']-1
                if q['n'] >= 30 or g > .005 or g < -.10: sell.add(s)
            cash += q['sh']*q['last']*YIELD.get(s, 0)/252
        eq.append(cash+uns+sum(q['sh']*q['last'] for q in pos.values())); log[d] = (acts, {s: '%+.1f%%' % (100*(q['last']/q['px']-1)) for s, q in pos.items()}); prev = d
    return tr, eq, log
if __name__ == '__main__':
    for a, b in (('2009-01-02', '2023-12-29'), ('2024-01-02', '2026-12-21')):
        tr, eq, log = go(a, b); m = run(P, a, b)
        print(a[:4], b[:4], 'independent: trades %d win %.1f%% total %+.1f%%  | simulator: trades %d win %.1f%% total %+.1f%%' % (len(tr), 100*sum(t[3] > 0 for t in tr)/len(tr), 100*(eq[-1]-1), m['n'], 100*m['win'], 100*m['ret']))
    for nm, p in (('winner', P), ('current bot', CUR)):
        m, o = run(p, '2009-01-02', '2026-12-21', raw=True); e = o[0]; print('\n' + nm, '18 years:', fmt(m)); print('  by year', ' '.join(f"{k}:{v*100:+.0f}%" for k, v in m['yr'].items()))
        pk, n = 1, 0
        for x in e:
            pk = max(pk, x)
            if x < pk*.85: n += 1; pk = x
        act = o[2] > 0; run_, best = 0, 0
        for z in act: run_ = 0 if z else run_+1; best = max(best, run_)
        wk = [act[i:i+5].any() for i in range(0, len(act), 5)]; c1 = ~np.isnan(signals(p)[0]); t0, t1 = span('2009-01-02', '2026-12-21'); c1 = c1[t0:t1+1].any(1); w = ~SPYUP[t0:t1+1]
        print('  15%% stop would have fired %d times | break-even win rate %.1f%% | weeks with an order %.0f%%, longest gap without one %d trading days | days with a pick when SPY is weak %.0f%%, strong %.0f%%' % (n, 100*-m['al']/(m['aw']-m['al']), 100*np.mean(wk), best, 100*c1[w].mean(), 100*c1[~w].mean()))
        st = [dates[i] for i in range(ti('2024-01-02'), ti('2024-01-02')+60, 2)]; q = np.array([run(p, s, '2026-12-21')['cagr'] for s in st])*100
        print('  exam result if started on 30 different days in early 2024: %+.1f%% to %+.1f%% a year, middle %+.1f%%' % (q.min(), q.max(), np.median(q)))
    tr, eq, log = go('2024-01-02', '2026-12-21'); print('\nDecember 2026: picks at the close | orders that morning | held at the close')
    for d in [d for d in dates if d >= '2026-12-01']: ps = picks(d); print(d, len(ps), ps[:5], '|', log[d][0], '|', log[d][1])
