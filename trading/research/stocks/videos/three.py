"""The three backtest rounds: the live rule against looser dip limits and the best extras. python3 three.py 1|2a|2b|3a|3b"""
import sys
q=sys.argv[1]; sys.argv=sys.argv[:1]
from yt_dip import *
import json
from data import OLD
names=np.array([str(s) for s in syms]); ones=np.ones((T,S),bool); wd=np.array([__import__('datetime').date.fromisoformat(str(d)[:10]).weekday() for d in dates])[:,None]
adx10=I('adxx',10)>30; base=pct(np.where(UP,FR,nan),UP)
W=[('LIVE: dip limit 30',{})]+[(f'dip limit {k}',dict(cand=gate(r2<k))) for k in (40,50,60,70)]
X=W+[('30 + ADX(10) over 30',dict(cand=gate((r2<30)&adx10))),('50 + ADX(10) over 30',dict(cand=gate((r2<50)&adx10))),('60 + ADX(10) over 30',dict(cand=gate((r2<60)&adx10))),('50, no Thursday signals',dict(cand=gate((r2<50)&(wd!=3)))),
  ('50 + more 12-month momentum',dict(cand=gate(r2<50,FR+.5*np.nan_to_num(m['mom12p'] if 'mom12p' in m else pct(np.where(E,m['mom12'],nan),E)))))]
if q=='1': bench(X,n=100,seed=101)
if q=='2a':
    P=set(json.load(open('/home/user/content-agent/trading/stock_pool.json'))['symbols']); print("only the 161 stocks the bot may buy"); bench(W,n=60,seed=202,out_=np.array([s not in P for s in names])); print('only the big companies of 2008 (least hindsight)'); bench(W,n=60,seed=203,out_=np.array([s not in OLD for s in names]))
if q=='2b':
    h=np.random.default_rng(7).permutation(S); A_=np.zeros(S,bool); A_[h[:S//2]]=True
    print('random half of the stocks'); bench(W,n=40,seed=204,out_=A_); print('the other half'); bench(W,n=40,seed=205,out_=~A_); print('recent: last 3 years | last 12 months'); bench(W,n=60,seed=206,periods=(('2023-12-22','2026-12-21'),('2025-12-22','2026-12-21')))
if q=='3a':
    print('three times the usual costs'); bench([(a,dict(b,cost=3.)) for a,b in W],n=60,seed=301)
    print('every second pick missed (order fails)'); r=np.random.default_rng(9); miss=r.random((T,S))<.5; bench([(a,dict(cand=gate((r2<k)&~miss))) for a,k in (('LIVE: dip limit 30',30),('dip limit 40',40),('dip limit 50',50),('dip limit 60',60),('dip limit 70',70))],n=60,seed=302)
if q=='3b':
    r=np.random.default_rng(303); D=[r.random(S)<.15 for _ in range(60)]; ys=[(f'{y}-01-02',f'{y}-12-31') for y in range(2010,2026)]+[('2026-01-02','2026-12-21')]; print('year by year, average of 60 reruns: live | 40 | 50 | 60 | 70'); win=np.zeros(4)
    for p in ys:
        z=[np.mean([(g(*p,drop=d,**k)[0][-1]-1)*100 for d in D]) for _,k in W]; win+=np.array(z[1:])>z[0]; print(p[0][:4],' '.join(f'{x:+7.1f}' for x in z))
    print('years better than live:',win.astype(int),'of',len(ys))
