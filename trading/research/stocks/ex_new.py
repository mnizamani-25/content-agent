"""The rules now live (+4% / -10% on the close) against the old +6% line: every period, year by year, next to SPY."""
from ex_core import *
A=lambda **k:k; V=[('old: sell line +6%',A()),('live: sell line +4%',A(tpc=.04))]; b='2026-12-21'
SPYR=lambda p:((SPYC[span(*p)[1]]/SPYC[span(*p)[0]-1])**(252/(span(*p)[1]-span(*p)[0]+1))-1)*100
print(f'{S-1} stocks. First line of each pair: all stocks, one run. Second: average of 100 reruns without a random 15% of stocks')
for p in (('2009-06-01',b),('2009-06-01','2017-12-29'),('2018-01-02',b),('2021-12-22',b),('2023-12-22',b),('2025-12-22',b)):
    print(f'\n{p[0]} to {p[1]}   (SPY, price only, {SPYR(p):+.1f}% a year)'); print(HEAD); R=reruns([v[1] for v in V],*p,n=100,seed=31)
    for i,(n,k) in enumerate(V): print(line(n,summ(*ex(*p,**k)))); print(line('   reruns',R[:,i].mean(0)))
    print(f'   +4% better in {np.mean(R[:,1,0]>R[:,0,0])*100:.0f}% of reruns')
t0,t1=span('2009-06-01',b); yr=np.array([int(str(d)[:4]) for d in dates[t0:t1+1]]); g=np.random.default_rng(5); D=[g.random(S)<.15 for _ in range(60)]
E=[np.array([ex('2009-06-01',b,drop=d,**k)[0] for d in D]) for _,k in V]; print('\nyear by year, average of 60 reruns: old, live, SPY')
for y in np.unique(yr):
    i=np.where(yr==y)[0]; f=lambda e:np.mean(e[:,i[-1]]/(e[:,i[0]-1] if i[0] else 1)-1)*100; q=SPYC[t0+i[-1]]/SPYC[t0+i[0]-1]-1; print(y,f'{f(E[0]):+6.1f} {f(E[1]):+6.1f} {q*100:+6.1f}')
