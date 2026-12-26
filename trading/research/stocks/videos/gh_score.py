"""How well does each formula sort stocks? For every day: do the stocks it ranks higher earn more in the bot's own trade (buy next open, live exits)?
Two groups: today's picks of the live screener, and the whole 100-stock pool. One score a month, so the t-value counts months. python3 gh_score.py PART PARTS"""
from yt_core import *
import gh_calc as G,time,pandas as pd,pickle
a,b=int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 1
t0=span('2008-01-02','2008-12-31')[0]
X=ev(LIVE_D,ent=np.ones((T,S),bool)); RET=np.full((T,S),nan); RET[X[:,0].astype(int),X[:,1].astype(int)]=X[:,2]
MASK=dict(picks=LIVE_ON&E&np.isfinite(RET),pool=E&np.isfinite(RET))
def rk(x): return pd.DataFrame(x).rank(axis=1).to_numpy()
def ic(F,M,ym,least):
    x=np.where(M&np.isfinite(F),F,nan); y=np.where(np.isfinite(x),RET,nan); x,y=rk(x),rk(y); n=np.isfinite(x).sum(1); d=n>=least
    x=x-np.nanmean(x,1,keepdims=True); y=y-np.nanmean(y,1,keepdims=True); v=np.sqrt(np.nansum(x*x,1)*np.nansum(y*y,1)); c=np.nansum(x*y,1)/np.where(v>0,v,nan); d&=np.isfinite(c); r=[]
    for lo,hi in HALF:
        k=np.zeros(T,bool); k[lo:hi+1]=True; k&=d
        if k.sum()<200: r+= [nan,nan]; continue
        g=pd.Series(c[k]).groupby(ym[k]).mean(); r+=[g.mean(),g.mean()/g.std()*np.sqrt(len(g))]
    return r
if __name__=='__main__':
    P=G.panel(*(q[t0:] for q in (O,H,L,C,V))); cut=T-t0-250; Q=G.panel(*(q[t0:t0+cut] for q in (O,H,L,C,V))); out=[]; skip=[]
    for nm,f in G.FILES[a::b]:
        try:
            s0=time.time(); F=G.formula(f,P).to_numpy(); Z=G.formula(f,Q).to_numpy(); x,y=F[cut-1],Z[cut-1]; bad=not np.allclose(x,y,equal_nan=True,rtol=1e-6,atol=1e-9)
            if bad: skip.append((nm,'uses later days')); continue
            W=np.full((T,S),nan); W[t0:]=F
            if np.isfinite(np.where(E,W,nan)).sum()<3e4: skip.append((nm,'almost empty')); continue
            out.append((nm,*ic(W,MASK['picks'],MON,5),*ic(W,MASK['pool'],MON,30),time.time()-s0))
        except G.No as q: skip.append((nm,'not understood: '+str(q)))
        except Exception as q: skip.append((nm,type(q).__name__+' '+str(q)[:80]))
    pickle.dump((out,skip),open(f'gh_{a}.pkl','wb')); print(len(out),'scored',len(skip),'skipped; slowest',sorted([(round(q[-1],1),q[0]) for q in out])[-3:]); print(skip[:40])
