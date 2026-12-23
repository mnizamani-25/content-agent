"""No-peeking test: rebuild every indicator from bars that END on a given day and compare with the full-history value."""
import pickle
from data import *
raw, _ = clean(pickle.load(open(BARS, 'rb'))); d, s, M = load(); g = np.random.default_rng(3); bad = n = 0
for sym in g.choice(s[1:], 60, replace=False):
    k = sorted(raw[sym]); k = [t for t in k if t in set(d)]
    for cut in g.integers(300, len(k), 4):
        a = np.array([raw[sym][t] for t in k[:cut]], float); I = indicators(*a.T); i, j = d.index(k[cut - 1]), s.index(sym)
        for q, v in I.items():
            x, y = float(v[-1]), float(M[q][i, j]); n += 1
            if not (np.isnan(x) and np.isnan(y)) and abs(x - y) > 1e-4 * max(1, abs(x)): bad += 1; print('differs', sym, k[cut - 1], q, x, y)
print(f'{n} indicator values rebuilt without future data, {bad} differ')
