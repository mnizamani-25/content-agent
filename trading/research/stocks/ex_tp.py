"""Sell winners sooner? Profit line judged on the close, from +3% to none, everything else unchanged. Args: port | trade | recent"""
import sys
from ex_core import *
A=lambda **k:k; TP=[.06,.03,.035,.04,.045,.05,.07,.08,.10,INF]; nm=['+6% (now)']+[f'+{x*100:.1f}%' if x<1 else 'no target' for x in TP[1:]]; a,b='2009-06-01','2026-12-21'
if sys.argv[1]=='port':
    for p in ((a,'2017-12-29'),('2018-01-02',b)): print('\n',p); show(nm,reruns([A(tpc=x) for x in TP],*p,n=120,seed=21))
if sys.argv[1]=='trade':
    Y=np.array([int(str(d)[:4]) for d in dates]); base=None; print('every passing stock on every day as its own trade')
    print(f"{'':12s} {'avg/trade':>9s} {'win%':>5s} {'days':>5s} {'avg per day held':>16s} {'touched +6%, unsold':>20s} | gap to +6% per trade, t (by month), years better")
    for x,n in zip(TP,nm):
        e=events(x); t=e[:,0].astype(int); r=e[:,1]*100; h=e[:,6]; s=f"{n:12s} {r.mean():+9.3f} {np.mean(r>0)*100:5.1f} {h.mean():5.1f} {r.sum()/h.sum():+16.4f} {np.mean(e[:,4]>0)*100:19.1f}% |"
        if base is None: base=r; print(s); continue
        g=r-base; u,iv=np.unique([str(dates[i])[:7] for i in t],return_inverse=True); m=np.bincount(iv,g)/len(g)*len(u); yb=[g[Y[t]==y].mean() for y in np.unique(Y[t])]
        print(s,f"{g.mean():+.3f}  t {m.mean()/m.std(ddof=1)*np.sqrt(len(u)):+.1f}  {sum(np.array(yb)>0)}/{len(yb)}")
if sys.argv[1]=='recent':
    V=[('+6% (now)',A()),('+4%',A(tpc=.04)),('+4.5%',A(tpc=.045)),('+5%',A(tpc=.05))]
    for p in (('2025-12-22',b),('2024-01-02',b)): print('\n',p); show([v[0] for v in V],reruns([v[1] for v in V],*p,n=200,seed=9))
    g=np.random.default_rng(4); D=[g.random(S)<.15 for _ in range(60)]; yr=[]
    for y in range(2010,2027): q=(f'{y}-01-01',f'{y}-12-31' if y<2026 else b); f=lambda k:np.mean([(ex(*q,drop=d,tpc=k)[0][-1]-1)*100 for d in D]); yr.append((y,f(.06),f(.04)))
    print('\n+4% minus +6%, points per year (60 reruns each, started fresh):',' '.join(f'{y}:{j-i:+.0f}' for y,i,j in yr),'| better in',sum(j>i for _,i,j in yr),'of',len(yr))
