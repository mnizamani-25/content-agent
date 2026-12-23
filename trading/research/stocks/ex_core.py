"""Fast exit tester. Same strategy and engine as hr_core (checked for equality), but any mix of exits can be switched on."""
from hr_core import *
nan=np.nan
order=np.argsort(np.where(np.isnan(SC),np.inf,-SC),axis=1,kind='stable')[:,:100]; CAND=np.where(np.take_along_axis(~np.isnan(SC),order,1),order,-1).astype(np.int64)
@njit(cache=True)
def simx(O,H,L,C,cand,drop,exitsig,size,t0,t1,tpc,slc,tpr,slr,trail,retp,resl,skip,sticky,slip,slipx,maxhold):
    """tpc/slc: judged on the close, sold next morning. tpr/slr/trail: orders resting at the broker, filled during the day.
    retp/resl: look again in the morning and only sell the winner/loser if the opening price is still past the line. skip[t]: the morning run did not happen."""
    cash,uns=1.0,0.0; ps=np.full(3,-1); sh=np.zeros(3); px=np.zeros(3); held=np.zeros(3,np.int64); last=np.zeros(3); why=np.zeros(3,np.int64); peak=np.zeros(3)
    n=t1-t0+1; eq=np.zeros(n); tr=np.zeros((6000,5)); nt=0
    for t in range(t0,t1+1):
        cash+=uns; uns=0.0; val=0.0; npos=0
        for i in range(3):
            if ps[i]>=0: val+=sh[i]*last[i]; npos+=1
        eqo=cash+val; miss=skip[t]
        if not miss:
            for i in range(3):
                s=ps[i]
                if s>=0 and why[i]>0 and not np.isnan(O[t,s]):
                    g=O[t,s]/px[i]-1
                    if (why[i]==1 and retp and g<=tpc) or (why[i]==2 and resl and g>=-slc): why[i]=0; continue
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
                    ps[i]=s; px[i]=O[t,s]*(1+slip[t]); sh[i]=a/px[i]; cash-=a; held[i]=0; last[i]=O[t,s]; why[i]=0; peak[i]=px[i]; npos+=1
        val=0.0
        for i in range(3):
            s=ps[i]
            if s<0: continue
            held[i]+=1
            if not np.isnan(C[t,s]):
                p=-1.0; k=0; lo=-1.0
                if not np.isnan(slr): lo=px[i]*(1-slr)
                if not np.isnan(trail): lo=max(lo,peak[i]*(1-trail))
                if lo>0 and L[t,s]<=lo: p=min(O[t,s],lo)*(1-slipx); k=4            # stop first if both could have filled
                elif not np.isnan(tpr) and H[t,s]>=px[i]*(1+tpr): p=max(O[t,s],px[i]*(1+tpr)); k=5
                if p>0: uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; tr[nt,1]=k; tr[nt,2]=t; tr[nt,3]=s; tr[nt,4]=held[i]; nt+=1; ps[i]=-1; why[i]=0; continue
                if H[t,s]>peak[i]: peak[i]=H[t,s]
                last[i]=C[t,s]; g=C[t,s]/px[i]-1
                w=3 if (exitsig[t,s] or held[i]>=maxhold) else 1 if g>tpc else 2 if g<-slc else 0
                if w>0 or not sticky: why[i]=w
            val+=sh[i]*last[i]
        eq[t-t0]=cash+uns+val
    return eq,tr[:nt]
@njit(cache=True)
def _events(O,H,L,C,SC,exitsig,t0,t1,slip,tp,sl):
    T,S=C.shape; out=np.full((400000,8),np.nan); n=0
    for t in range(t0,t1):
        for s in range(S):
            if np.isnan(SC[t,s]) or np.isnan(O[t+1,s]): continue
            ok=True
            for h in range(1,22):
                if t+h>=T or np.isnan(C[t+h,s]) or np.isnan(O[t+h,s]): ok=False; break
            if not ok: continue
            px=O[t+1,s]*(1+slip[t]); up=0; dn=0
            for h in range(1,21):
                d=t+h; g=C[d,s]/px-1; w=3 if exitsig[d,s] else 1 if g>tp else 2 if g<-sl else 4 if h>=20 else 0
                if H[d,s]>=px*1.06 and g<=.06 and up==0 and w==0: up=h
                if L[d,s]<=px*.90 and g>=-.10 and dn==0 and w==0: dn=h
                if w>0: out[n]=np.array([t,O[d+1,s]*(1-slip[t])/px-1,w,g,up,dn,h,O[d+1,s]/px-1]); n+=1; break
    return out[:n]
def events(tp=.06,sl=.10,a='2009-06-01',b='2026-12-21'):
    """Every stock that passed on every day as its own trade (no luck about which three were held). Columns: day, result, why sold (1 target, 2 stop, 3 bounce,
    4 time), gain at the deciding close, day it touched +6% / -10% without closing there or being sold that day (0 = never), days held, gain at the next open."""
    t0,t1=span(a,b); return _events(O,H,L,C,SC,EX,t0-1,t1-21,COST,tp,sl)
NOSKIP=np.zeros(T,np.bool_); NODROP=np.zeros(S,np.bool_); INF=1e9
def ex(a,b,tpc=.06,slc=.10,tpr=nan,slr=nan,trail=nan,retp=False,resl=False,skip=NOSKIP,sticky=True,drop=NODROP,slip=COST,slipx=.001,maxhold=20,exitsig=EX):
    t0,t1=span(a,b); return simx(O,H,L,C,CAND,drop,exitsig,SZ,t0,t1,tpc,slc,tpr,slr,trail,retp,resl,skip,sticky,slip,slipx,maxhold)
def reruns(variants,a,b,n=100,drop=.15,seed=11):
    g=np.random.default_rng(seed); D=[g.random(S)<drop for _ in range(n)]; return np.array([[summ(*ex(a,b,drop=d,**v)) for v in variants] for d in D])   # n x variants x 8
def show(names,R,base=0,extra=None):
    print(f"{'':52s} {'%/yr':>6s} {'win%':>5s} {'avgW':>5s} {'avgL':>5s} {'worst':>6s} {'drop':>5s} {'tr/yr':>5s} {'<-12%/yr':>8s} | gap to first row: mean, 80% range, better in")
    for i,nm in enumerate(names):
        m=R[:,i].mean(0); d=R[:,i,0]-R[:,base,0]; print(f"{nm:52s} {m[0]:+6.1f} {m[1]:5.1f} {m[2]:+5.1f} {m[3]:+5.1f} {m[4]:+6.1f} {m[5]:+5.0f} {m[6]:5.0f} {m[7]:8.1f} | {d.mean():+5.1f}  {np.percentile(d,10):+5.1f} to {np.percentile(d,90):+5.1f}  {np.mean(d>0)*100:3.0f}%")
