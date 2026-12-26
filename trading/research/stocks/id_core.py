"""Idea tester: the live rule (+4%/-10% on the close) with one thing changed at a time. simg is checked against ex() before use."""
import sys
from ex_core import *
def cands(sc): o=np.argsort(np.where(np.isnan(sc),np.inf,-sc),axis=1,kind='stable')[:,:100]; return np.where(np.take_along_axis(~np.isnan(sc),o,1),o,-1).astype(np.int64)
@njit(cache=True)
def simg(O,H,L,C,cand,drop,exitsig,size,t0,t1,maxpos,tpc,slc,maxhold,slip,lim,gapmax,scale,scdrop,park,mret,cap,extra):
    """lim: buy only if the day trades this far under the last close. gapmax: skip a stock that already opened this far above it. scale: share of the slot kept back
    and added once if a close is scdrop under cost; extra: more of the slot added then, if there is idle cash.
    cap[t]: how many positions may be open after the close of day t. park: idle settled cash earns the market's return that day."""
    cash,uns=1.0,0.0; ps=np.full(maxpos,-1); sh=np.zeros(maxpos); px=np.zeros(maxpos); held=np.zeros(maxpos,np.int64); last=np.zeros(maxpos); why=np.zeros(maxpos,np.int64); back=np.zeros(maxpos); add=np.zeros(maxpos,np.bool_)
    n=t1-t0+1; eq=np.zeros(n); inv=np.zeros(n); tr=np.zeros((20000,5)); nt=0
    for t in range(t0,t1+1):
        if park: uns*=1-slip[t]
        cash+=uns; uns=0.0; val=0.0; npos=0
        for i in range(maxpos):
            if ps[i]>=0: val+=sh[i]*last[i]; npos+=1
        eqo=cash+val
        for i in range(maxpos):
            s=ps[i]
            if s>=0 and why[i]>0 and not np.isnan(O[t,s]):
                p=O[t,s]*(1-slip[t]); uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; tr[nt,1]=why[i]; tr[nt,2]=t; tr[nt,3]=s; tr[nt,4]=held[i]; nt+=1; ps[i]=-1; why[i]=0; npos-=1; add[i]=False
            elif s>=0 and add[i] and not np.isnan(O[t,s]):
                a=min(cash,back[i]); add[i]=False; back[i]=0.0
                if a>0: p=O[t,s]*(1+slip[t]); k=a/p; px[i]=(px[i]*sh[i]+a)/(sh[i]+k); sh[i]+=k; cash-=a
        if t>t0:
            tried=npos
            for j in range(cand.shape[1]):
                if tried>=min(maxpos,cap[t-1]): break
                s=cand[t-1,j]
                if s<0: break
                if drop[s] or np.isnan(O[t,s]): continue
                dup=False
                for i in range(maxpos):
                    if ps[i]==s: dup=True
                if dup: continue
                if O[t,s]/C[t-1,s]-1>gapmax: continue
                want=eqo/maxpos*size[t-1,s]; a=min(cash,want)
                if a<want/2*.999: break
                tried+=1; p=O[t,s]
                if lim>0:
                    q=C[t-1,s]*(1-lim)
                    if L[t,s]>q: continue
                    p=min(p,q)
                i=0
                while ps[i]>=0: i+=1
                ps[i]=s; px[i]=p*(1+slip[t]); b=a*(1-scale); back[i]=a-b+want*extra; cash-=(a*slip[t] if park else 0.0); sh[i]=b/px[i]; cash-=b; held[i]=0; last[i]=p; why[i]=0; add[i]=False; npos+=1
        if park and cash>0: cash*=1+mret[t]
        val=0.0
        for i in range(maxpos):
            s=ps[i]
            if s<0: continue
            held[i]+=1
            if not np.isnan(C[t,s]):
                last[i]=C[t,s]; g=C[t,s]/px[i]-1; w=3 if (exitsig[t,s] or held[i]>=maxhold) else 1 if g>tpc else 2 if g<-slc else 0
                if w>0: why[i]=w
                elif back[i]>0 and g<-scdrop: add[i]=True
            val+=sh[i]*last[i]
        eq[t-t0]=cash+uns+val; inv[t-t0]=val/(cash+uns+val)
    return eq,tr[:nt],inv
MR=np.nan_to_num(np.r_[0,M['c'][1:,0]/M['c'][:-1,0]-1]); LIVE=dict(cand=CAND,maxpos=3,tpc=.04,slc=.10,maxhold=20,lim=0.,gapmax=9.,scale=0.,scdrop=.03,park=False,exitsig=EX,size=SZ,cap=np.full(len(dates),99,np.int64),extra=0.,cost=1.,mret=MR)
def g(a,b,drop=NODROP,**k):
    q={**LIVE,**k}; t0,t1=span(a,b); return simg(O,H,L,C,q['cand'],drop,q['exitsig'],q['size'],t0,t1,q['maxpos'],q['tpc'],q['slc'],q['maxhold'],COST*q['cost'],q['lim'],q['gapmax'],q['scale'],q['scdrop'],q['park'],q['mret'],q['cap'],q['extra'])
P1,P2=('2009-06-01','2017-12-29'),('2018-01-02','2026-12-21')
def sharpe(eq): r=np.diff(np.r_[1,eq])/np.r_[1,eq[:-1]]; return r.mean()/r.std()*np.sqrt(252)
def bench(V,n=60,seed=41,base=0,periods=(P1,P2),out_=None):
    """V: list of (name, settings). Every variant sees the same reruns. Prints both halves side by side; returns the arrays."""
    r=np.random.default_rng(seed); D=[(r.random(S)<.15)|(NODROP if out_ is None else out_) for _ in range(n)]; out=[]
    for p in periods:
        Z=[]
        for d in D:
            row=[]
            for _,k in V: e,tr,iv=g(*p,drop=d,**k); row.append(np.r_[summ(e,tr),sharpe(e),iv.mean()*100])
            Z.append(row)
        out.append(np.array(Z))
    print(f"{'':50s}|"+''.join(f"  {p[0][:4]}-{p[1][2:4]}: %/yr  win  drop  >12%L Shrp better |" for p in periods))
    for i,(nm,_) in enumerate(V):
        s=f'{nm:50s}|'
        for Z in out: m=Z[:,i].mean(0); s+=f"{m[0]:+15.1f} {m[1]:4.0f} {m[5]:+5.0f} {m[7]:6.1f} {m[8]:4.2f} {np.mean(Z[:,i,0]>Z[:,base,0])*100:4.0f}%  |"
        print(s)
    return out
if __name__=='__main__':
    x=ex(P1[0],P2[1],tpc=.04); y=g(P1[0],P2[1]); print('same as the study engine:',abs(x[0][-1]/y[0][-1]-1)<1e-9,len(x[1]),len(y[1]),'| money at work %.0f%% of the time'%(y[2].mean()*100),'Sharpe %.2f'%sharpe(y[0]))
