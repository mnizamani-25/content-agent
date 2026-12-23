"""How often should the bot look at its positions? The live rule (+4% / -10% / bounce / 20 days, judged on the close, sold next morning) plus looks during the day.
Prices at the looks: real hourly ones (last year only) or modelled ones (each day's open, high, low and close filled in with the hourly shape of a real day of another stock)."""
import sys,os,json
from ex_core import *
HOURLY=os.environ.get('HOURLY','/tmp/claude-0/s/472803025735/scratchpad/bt/stk/hourly.npy')
OUT_=os.environ.get('CHECKS_DIR','/tmp/claude-0/s/472803025735/scratchpad/bt/checks/'); POOL_=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','stock_pool.json')))['symbols']; INPOOL=np.array([str(s) in POOL_ for s in syms])
def bounce_price():
    """Price at which the 2-day RSI would pass 90 if the day closed there (needs yesterday's averages only)."""
    R=np.full((T,S),np.nan)
    for s in range(S):
        k=np.where(~np.isnan(C[:,s]))[0]; c=C[k,s]; n=len(c)
        if n<10: continue
        d=np.diff(c,prepend=c[0]); up,dn=np.clip(d,0,None),np.clip(-d,0,None); au,ad=up[1:3].mean(),dn[1:3].mean()
        for i in range(3,n):
            x=9*ad-au; R[k[i],s]=c[i-1]+(x if x>=0 else x/9)                       # up move needed, or down move allowed
            au=(au+up[i])/2; ad=(ad+dn[i])/2
    return R
RT=bounce_price()
@njit(cache=True)
def simk(O,C,P,RT,cand,drop,exitsig,size,t0,t1,utp,usl,urs,tpc,slc,slip,maxhold):
    """utp/usl/urs[k]: act on the profit line / loss line / bounce at look k (0 = the morning run looks at the live price too, 1..6 = 10:00..15:00)."""
    cash,uns=1.0,0.0; ps=np.full(3,-1); sh=np.zeros(3); px=np.zeros(3); held=np.zeros(3,np.int64); last=np.zeros(3); why=np.zeros(3,np.int64)
    n=t1-t0+1; eq=np.zeros(n); tr=np.zeros((8000,5)); nt=0; nodata=0
    for t in range(t0,t1+1):
        cash+=uns; uns=0.0; val=0.0; npos=0
        for i in range(3):
            if ps[i]>=0: val+=sh[i]*last[i]; npos+=1
        eqo=cash+val
        for i in range(3):
            s=ps[i]
            if s<0 or np.isnan(O[t,s]): continue
            g=O[t,s]/px[i]-1
            if why[i]==0 and ((utp[0] and g>tpc) or (usl[0] and g<-slc) or (urs[0] and O[t,s]>RT[t,s])): why[i]=10 if g>0 else 20
            if why[i]>0:
                p=O[t,s]*(1-slip[t]); uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; tr[nt,1]=why[i]; tr[nt,2]=t; tr[nt,3]=s; tr[nt,4]=held[i]; nt+=1; ps[i]=-1; why[i]=0; npos-=1
        if t>t0:
            for j in range(cand.shape[1]):
                if npos>=3: break
                s=cand[t-1,j]
                if s<0: break
                if drop[s] or np.isnan(O[t,s]) or s==ps[0] or s==ps[1] or s==ps[2]: continue
                want=eqo/3*size[t-1,s]; a=min(cash,want)
                if a<want/2*.999: break
                i=0
                while ps[i]>=0: i+=1
                ps[i]=s; px[i]=O[t,s]*(1+slip[t]); sh[i]=a/px[i]; cash-=a; held[i]=0; last[i]=O[t,s]; why[i]=0; npos+=1
        val=0.0
        for i in range(3):
            s=ps[i]
            if s<0: continue
            held[i]+=1
            if not np.isnan(C[t,s]):
                p=-1.0; k2=0
                for k in range(1,7):
                    if utp[k] or usl[k] or urs[k]:
                        q=P[t,s,k-1]
                        if np.isnan(q): nodata+=1; continue
                        g=q/px[i]-1
                        if (utp[k] and g>tpc) or (usl[k] and g<-slc) or (urs[k] and q>RT[t,s]): p=q*(1-slip[t]); k2=(11 if g>tpc else 21 if g<-slc else 31); break
                if p>0: uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; tr[nt,1]=k2; tr[nt,2]=t; tr[nt,3]=s; tr[nt,4]=held[i]; nt+=1; ps[i]=-1; why[i]=0; continue
                last[i]=C[t,s]; g=C[t,s]/px[i]-1
                if exitsig[t,s] or held[i]>=maxhold or g>tpc or g<-slc: why[i]=1
            val+=sh[i]*last[i]
        eq[t-t0]=cash+uns+val
    return eq,tr[:nt],nodata
@njit(cache=True)
def sigk(O,C,P,RT,SC,exitsig,t0,t1,utp,usl,urs,tpc,slc,slip,maxhold):
    """Every stock that passed on every day as its own trade. Columns: signal day, stock, result, days held."""
    T,S=C.shape; out=np.full((400000,4),np.nan); n=0
    for t in range(t0,t1):
        for s in range(S):
            if np.isnan(SC[t,s]) or np.isnan(O[t+1,s]): continue
            sp=slip[t]; px=O[t+1,s]*(1+sp); r=np.nan; h=0
            for h in range(1,maxhold+1):
                d=t+h
                if d>=T-1 or np.isnan(C[d,s]): break
                if h>1 and not np.isnan(O[d,s]):
                    g=O[d,s]/px-1
                    if (utp[0] and g>tpc) or (usl[0] and g<-slc) or (urs[0] and O[d,s]>RT[d,s]): r=O[d,s]*(1-sp)/px-1; break
                hit=False
                for k in range(1,7):
                    if utp[k] or usl[k] or urs[k]:
                        q=P[d,s,k-1]
                        if np.isnan(q): continue
                        g=q/px-1
                        if (utp[k] and g>tpc) or (usl[k] and g<-slc) or (urs[k] and q>RT[d,s]): r=q*(1-sp)/px-1; hit=True; break
                if hit: break
                g=C[d,s]/px-1
                if exitsig[d,s] or h>=maxhold or g>tpc or g<-slc: r=O[d+1,s]*(1-sp)/px-1; break
            out[n,0]=t; out[n,1]=s; out[n,2]=r; out[n,3]=h; n+=1
    return out[:n]
fl=lambda ks: np.array([k in ks for k in range(7)]); NONE=fl(())
PLAN={'now: once a day':(), '2 a day (1pm)':(4,), '3 a day (1pm, 3pm)':(4,6), '4 a day (12, 2, 3pm)':(3,5,6), 'every hour':(1,2,3,4,5,6)}
def var(ks,side='both',live=False):
    k=fl(tuple(ks)+((0,) if live else ())); return dict(utp=k if side in('both','profit','all') else NONE,usl=k if side in('both','loss','all') else NONE,urs=k if side=='all' else NONE)
def go2(P,v,a,b,drop=NODROP,tpc=.04,slc=.10,slip=COST):
    t0,t1=span(a,b); return simk(O,C,P,RT,CAND,drop,EX,SZ,t0,t1,v['utp'],v['usl'],v['urs'],v.get('tpc',tpc),v.get('slc',slc),slip,20)
def sg(P,v,a,b,sc=None): t0,t1=span(a,b); return sigk(O,C,P,RT,SC if sc is None else sc,EX,t0-1,t1-21,v['utp'],v['usl'],v['urs'],v.get('tpc',.04),v.get('slc',.10),COST,20)
MON_=np.array([int(str(d)[:4])*12+int(str(d)[5:7]) for d in dates])
def paired(x,base,t):
    """Average gap per trade, and its t-value with whole months as the unit (trades of the same weeks are not independent)."""
    d=x-base; k=~np.isnan(d); d=d[k]; m=MON_[t[k].astype(int)]; b=np.array([d[m==u].sum()-d.mean()*(m==u).sum() for u in np.unique(m)]); return d.mean()*100,d.mean()/max(np.sqrt((b**2).sum())/len(d),1e-12)
def model(seed,a,b='2026-12-21'):
    g=np.random.default_rng(seed); real=np.load(HOURLY).astype(np.float32); G=12; rg=H-L; ok=rg>0; w=np.where(ok,rg,1); cell=np.clip(((np.where(ok,(O-L)/w,.5))*G).astype(int),0,G-1)*G+np.clip(((np.where(ok,(C-L)/w,.5))*G).astype(int),0,G-1)
    full=(~np.isnan(real)).all(2)&ok; t_,s_=np.where(full); shape=np.clip((real[t_,s_]-L[t_,s_][:,None])/rg[t_,s_][:,None],0,1).astype(np.float32); dc=cell[t_,s_]; par=s_%2
    P=np.full((T,S,6),np.nan,np.float32); t0,t1=span(a,b); ti,si=np.where(~np.isnan(C)&(np.arange(T)[:,None]>=t0)&(np.arange(T)[:,None]<=t1)); c=cell[ti,si]; o_=np.argsort(c,kind='stable'); ti,si,c=ti[o_],si[o_],c[o_]; lo=np.searchsorted(c,np.arange(G*G+1))
    for q in range(G*G):
        for p in (0,1):
            m=np.arange(lo[q],lo[q+1]); m=m[si[m]%2==p]
            if not len(m): continue
            d=np.where((dc==q)&(par==1-p))[0]
            if len(d)<5: d=np.where(dc//G==q//G)[0]
            P[ti[m],si[m]]=L[ti[m],si[m]][:,None]+shape[g.choice(d,len(m))]*rg[ti[m],si[m]][:,None]
    return P
def rr(P,vs,a,b,n=60,seed=5,keep=None,drop=.15):
    g=np.random.default_rng(seed); D=[(g.random(S)<drop)|(~keep if keep is not None else False) for _ in range(n)]; return np.array([[summ(*go2(P,v,a,b,d)[:2]) for v in vs] for d in D])
