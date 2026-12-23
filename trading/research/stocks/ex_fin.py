"""The finalists side by side, the same on the 161 stocks the live bot may trade, and how big the account must be before a slot buys whole shares."""
from ex_core import *
import json,os
A=lambda **k:k; a,b='2009-06-01','2026-12-21'
V=[('now: +6% / -10% on the close',A()),('+4% / -10% on the close',A(tpc=.04)),('+4% on the close, -10% stop rests at broker',A(tpc=.04,slr=.10,slc=INF)),('+6% target and -10% stop both rest at broker',A(tpr=.06,slr=.10,tpc=INF,slc=INF)),('+4% limit rests at broker, -10% on the close',A(tpr=.04,tpc=INF))]
print('2009-2026, 150 reruns'); R=reruns([v[1] for v in V],a,b,n=150); show([v[0] for v in V],R)
POOL=set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../stock_pool.json')))['symbols']); nd=np.array([s not in POOL for s in syms]); g=np.random.default_rng(8)
print('\nonly the 161 stocks the live bot may trade'); 
for p in ((a,'2017-12-29'),('2018-01-02',b)):
    D=[nd|(g.random(S)<.15) for _ in range(80)]; Q=np.array([[summ(*ex(*p,drop=d,**v[1])) for v in V[:2]] for d in D]); print(p); show([v[0] for v in V[:2]],Q)
# whole shares: how big must the account be before a slot buys at least one share?
t0,t1=span('2025-12-22',b); rows=[]
for s in range(20):
    d=nd|(g.random(S)<.15); eq,tr=ex('2025-12-22',b,drop=d)
    for r in tr: t,k=int(r[2]),int(r[3]); rows.append((C[t,k],SZ[t,k]))
rows=np.array(rows); print('\nlast year\'s trades: middle share price $%.0f'%np.median(rows[:,0])); 
for acct in (75,150,300,600,1000,2000,3000,5000,10000): print(f'  account ${acct}: a slot buys at least 1 whole share in {np.mean(acct/3*rows[:,1]>=rows[:,0])*100:.0f}% of trades, and wastes under 20% to rounding in {np.mean((acct/3*rows[:,1]>=rows[:,0])&(np.floor(acct/3*rows[:,1]/rows[:,0])*rows[:,0]/(acct/3*rows[:,1])>=.8))*100:.0f}%')
px=C[t1][~nd]; print('live list prices now: under $25:',int((px<25).sum()),'of',len(px))
