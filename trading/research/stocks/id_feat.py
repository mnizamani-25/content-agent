"""Extra columns for the ideas: beta, dip against the market and against each stock's closest peers, news-like days, quiet/busy volume."""
from id_core import *
import os
T=len(dates); m={k:M[k].astype(float) for k in ('ret1','ret5','vol20','rvol','rsi2','ibs','hi52','d200','d50','ret5v','mom12','mom6','mom1','adx','mhist','macd','dvol','z20','mfi','stoch','rsi14','fib60')}
MON=np.array([str(d)[:7] for d in dates]); mk=m['ret1'][:,0]; spyc=M['c'][:,0]
def _peers():
    B=np.full((T,S),np.nan); P=np.full((T,S),np.nan); R=m['ret1']; first=[i for i in range(300,T) if MON[i]!=MON[i-1]]+[T]
    for a,b in zip(first[:-1],first[1:]):
        w=R[a-252:a]; ok=np.isfinite(w).mean(0)>.98; x=np.nan_to_num(w); mm=x[:,0]-x[:,0].mean(); be=(mm@(x-x.mean(0)))/(mm@mm); B[a:b]=np.where(ok,be,np.nan)
        e=x-x.mean(0)-np.outer(mm,be); e/=np.sqrt((e**2).sum(0))+1e-12; c=e.T@e; c[:,~ok]=-9; c[:,0]=-9; np.fill_diagonal(c,-9); top=np.argsort(-c,axis=1)[:,:8]
        r5=m['ret5'][a:b]; P[a:b]=np.where(ok,np.nanmean(r5[:,top],axis=2),np.nan)
    return B,P
BETA,PEER5=_peers()
RES5=m['ret5']-BETA*m['ret5'][:,[0]]; RESZ=RES5/(m['vol20']*np.sqrt(5)); REL5=m['ret5']-PEER5
def lagm(x,n=1): r=np.full_like(x,np.nan); r[n:]=x[:-n]; return r
def anyin(x,n): c=np.cumsum(np.vstack([np.zeros((1,x.shape[1])),x.astype(float)]),0); r=np.zeros_like(x,dtype=bool); r[n-1:]=(c[n:]-c[:-n])>0; return r
NEWSDAY=(m['rvol']>=1.8)&(np.abs(m['ret1'])>=2.5*lagm(m['vol20'])); GAPDN=(O/lagm(C)-1)<-.02
DN3=(m['ret1']<0)&(lagm(m['ret1'])<0)&(lagm(m['ret1'],2)<0); dv=np.nan_to_num(M['c']*M['v']) if 'v' in M else None
SPYD=dict(d200=M['d200'][:,0].astype(float),d50=M['d50'][:,0].astype(float),rsi2=M['rsi2'][:,0].astype(float),vol20=M['vol20'][:,0].astype(float)*np.sqrt(252)*100)
col=lambda x:np.repeat(np.asarray(x)[:,None],S,1)
@njit(cache=True)
def _ev(O,C,SC,exitsig,t0,t1,slip,tp,sl,mh):
    out=np.empty((600000,5)); n=0
    for t in range(t0,t1):
        for s in range(C.shape[1]):
            if np.isnan(SC[t,s]) or np.isnan(O[t+1,s]): continue
            px=O[t+1,s]*(1+slip[t+1])
            for h in range(1,mh+2):
                u=t+h
                if u>=C.shape[0]-1: break
                if np.isnan(C[u,s]): continue
                g=C[u,s]/px-1
                if exitsig[u,s] or h>=mh or g>tp or g<-sl:
                    v=u+1
                    while v<C.shape[0]-1 and np.isnan(O[v,s]): v+=1
                    if np.isnan(O[v,s]): break
                    out[n,0]=t; out[n,1]=s; out[n,2]=O[v,s]*(1-slip[v])/px-1; out[n,3]=h; out[n,4]=C[u,s]/px-1; n+=1; break
    return out[:n]
def allev(tp=.04,sl=.10,mh=20,a=P1[0],b=P2[1],sc=SC,ex_=EX): t0,t1=span(a,b); return _ev(O,C,sc,ex_,t0,t1,COST,tp,sl,mh)
def diff(E,keep,lo,hi):
    """mean result and win rate of kept against skipped trades, with a t-value that counts each month once"""
    i=(E[:,0]>=lo)&(E[:,0]<=hi); y=E[i,2]*100; k=keep[E[i,0].astype(int),E[i,1].astype(int)]; mo=MON[E[i,0].astype(int)]
    if k.sum()<50 or (~k).sum()<50: return None
    x=k-k.mean(); b=(x@y)/(x@x); e=y-y.mean()-b*x; _,g=np.unique(mo,return_inverse=True); v=np.sqrt((np.bincount(g,x*e)**2).sum())/(x@x)
    return k.mean()*100,y[k].mean(),y[~k].mean(),(y[k]>0).mean()*100,(y[~k]>0).mean()*100,b/v
def filt(names,n=40,seed=43):
    E=allev(); h=[span(*p) for p in (P1,P2)]; V=[('live: no extra rule',{})]
    print(f"every passing stock as a trade ({len(E)}): kept against skipped"); print(f"{'':50s}|"+''.join(f"  {p[0][:4]}-{p[1][2:4]}: kept%  avg kept/skipped  win kept/skipped     t |" for p in (P1,P2)))
    for nm,k in names:
        s=f'{nm:50s}|'
        for lo,hi in h:
            r=diff(E,k,lo,hi); s+=' '*57+'|' if r is None else f"{r[0]:15.0f}   {r[1]:+5.2f} / {r[2]:+5.2f}     {r[3]:4.1f} / {r[4]:4.1f}   {r[5]:+5.1f}  |"
        print(s); V.append((nm,dict(cand=cands(np.where(k,SC,np.nan)))))
    print(); return bench(V,n=n,seed=seed)
def vix(path=os.environ.get('VIX_CSV','/tmp/claude-0/s/472803025735/scratchpad/bt/ideas/vix.csv')):
    """VIX close per trading day and its 3-month average. The file is date,close from Robinhood get_index_historicals, three bad one-day prints removed."""
    d=dict(l.strip().split(',') for l in open(path)); V=np.full(T,np.nan); last=np.nan
    for i,x in enumerate(dates): last=float(d.get(str(x)[:10],last)); V[i]=last
    return V,np.array([np.nanmean(V[max(0,i-62):i+1]) if i>62 else np.nan for i in range(T)])
