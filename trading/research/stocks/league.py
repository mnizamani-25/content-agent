"""How each indicator did on its own, by period. Reported for interest; the tuning rounds only see their own training years."""
from screen import *
E, F, Q, R = setup(); P = [('2000-10-02', '2008-12-31'), ('2009-01-02', '2013-12-31'), ('2014-01-02', '2018-12-31'), ('2019-01-02', '2023-12-29')]
print('Pool average 5-day return by period:', [f"{np.nanmean(F[1][span(*p)[0]:span(*p)[1]+1])*100:+.2f}%" for p in P])
print('\nSETUPS: average extra 5-day return of ALL matching stocks vs the pool (t-value), 4 periods')
def allmatch(ok):
    x = np.nanmean(np.where(ok, F[0], np.nan), 1) - F[1]; out = []
    for p in P:
        t0, t1 = span(*p); y = x[t0:t1 + 1]; y = y[~np.isnan(y)]; out.append((y.mean() * 100, y.mean() / y.std() * np.sqrt(len(y) / 5)) if len(y) > 60 else (np.nan, np.nan))
    return out
for name, D in (('trend', TREND), ('setup', SETUP), ('quality', Q)):
    for k, v in D.items():
        if v is None: continue
        r = allmatch(E & v); print(f'{name:8s}{k:30s}' + '  '.join(f'{a:+.2f}% ({t:+.1f})' for a, t in r) + f'   same sign in {max(sum(a>0 for a,_ in r), sum(a<0 for a,_ in r))}/4')
print('\nRANKINGS: top 5 by each measure vs the pool')
for k, v in R.items():
    r = [measure(E, v, F, *p) for p in P]; print(f'rank    {k:30s}' + '  '.join(f"{x['edge']*100:+.2f}% ({x['t']:+.1f})" for x in r) + f"   same sign in {max(sum(x['edge']>0 for x in r), sum(x['edge']<0 for x in r))}/4")
