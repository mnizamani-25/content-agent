"""Grid search on a training window. Selection rule fixed before looking at any unseen data."""
import itertools, sys, time, pickle
from multiprocessing import Pool
from strat import *

def evalsig(args):
    sp, exg, a, b = args
    sc, sz = signals(sp); t0, t1 = span(a, b); out = []
    cand = (~np.isnan(sc[t0:t1 + 1])).any(1).mean()
    if cand < exg['mincand']:
        return out
    for ex in exg['exit']:
        xs = exits(dict(exit=ex))
        for mh, tk, st, mp in itertools.product(exg['maxhold'], exg['take'], exg['stop'], exg['maxpos']):
            r = sim(M['o'], M['c'], sc, xs, sz, t0, t1, mp, mh, tk, st, 0.0005, True, 0.5 / mp, YLD)
            m = stats(*r, sc, t0, t1, dates)
            out.append((dict(sp, exit=ex, maxhold=mh, take=tk, stop=st, maxpos=mp, minfrac=0.5 / mp), m))
    return out

def search(sigs, exg, a, b):
    t = time.time()
    with Pool(4) as pool:
        res = [r for x in pool.imap_unordered(evalsig, [(s, exg, a, b) for s in sigs], chunksize=4) for r in x]
    print(f'{len(res)} settings tried on {a[:4]}-{b[:4]} in {time.time()-t:.0f}s'); return res

def good(m, pf=1.2, dd=-0.20, posyr=0.7, tpy=80, cagr=0.03):
    y = list(m['yr'].values())
    return m['pf'] >= pf and m['dd'] >= dd and np.mean([v > 0 for v in y]) >= posyr and m['tpy'] >= tpy and m['cagr'] >= cagr

AX = ('ind', 'thr', 'trend', 'uni', 'regime', 'rank', 'exit', 'maxhold', 'take', 'stop', 'maxpos', 'weak_thr', 'weak_trend', 'weak_size', 'guard', 'vsize')
def key(p): return tuple(str(p.get(k)) for k in AX)
def smooth(res, grids):
    """Average win rate / PF with one-step neighbours, so a lucky spike does not win."""
    d = {key(p): m for p, m in res}; out = []
    for p, m in res:
        w, f = [m['win']], [m['pf']]
        for k, vals in grids.items():
            sv = [str(v) for v in vals]
            if str(p.get(k)) not in sv: continue
            i = sv.index(str(p.get(k)))
            for jn in (i - 1, i + 1):
                if 0 <= jn < len(vals):
                    q = d.get(key(dict(p, **{k: vals[jn]})))
                    if q: w.append(q['win']); f.append(q['pf'])
        out.append((p, m, np.mean(w), np.mean(np.minimum(f, 4))))
    return out
def blocks(p, bl):
    return [run(p, *b) for b in bl]
def short(p):
    return ' '.join(f"{k}={p[k]}" for k in AX if k in p and str(p[k]) != 'nan')
