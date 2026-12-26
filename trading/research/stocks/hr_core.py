import sys,numpy as np; sys.path.insert(0,'/home/user/content-agent/trading/research/stocks')
from strat import *
W=dict(screen=('mom12up','rsi2<30','trending(adx>20)','mix mom1 dip0.5 vol0 macd0.5 fib0'),N=100)
SC,E=screen_scores(W); SC=SC.astype(float); SZ=sizes(.02); EX=exit_sig('rsi90'); O,H,L,C=(M[k].astype(float) for k in 'ohlc')
@njit(cache=True)
def simh(O,H,L,C,P,score,exitsig,size,t0,t1,use,tp,sl,exact,slip):
    """Current rules (6% / 10% judged on the close, sold next open) plus checks during the day.
    use[k]: look at check time k (0..5 = 10:00..15:00). tp/sl: which sides the day checks act on. exact: broker-style orders filled at the level."""
    S=O.shape[1]; cash,uns=1.0,0.0; sh=np.zeros(S); px=np.zeros(S); held=np.zeros(S,np.int64); last=np.zeros(S); sell=np.zeros(S,np.bool_)
    n=t1-t0+1; eq=np.zeros(n); tr=np.zeros((20000,4)); nt=0; nodata=0
    for t in range(t0,t1+1):
        cash+=uns; uns=0.0; val=0.0; npos=0
        for s in range(S):
            if sh[s]>0: val+=sh[s]*last[s]; npos+=1
        eqo=cash+val
        for s in range(S):
            if sh[s]>0 and sell[s] and not np.isnan(O[t,s]):
                p=O[t,s]*(1-slip[t]); uns+=sh[s]*p; tr[nt,0]=p/px[s]-1; tr[nt,1]=0; tr[nt,2]=t; tr[nt,3]=s; nt+=1; sh[s]=0; sell[s]=False; npos-=1
        if t>t0:
            done=np.zeros(S,np.bool_)
            while npos<3:
                best=-1; bv=-1e18
                for s in range(S):
                    v=score[t-1,s]
                    if not done[s] and sh[s]==0 and not np.isnan(v) and v>bv and not np.isnan(O[t,s]): bv=v; best=s
                if best<0: break
                done[best]=True; want=eqo/3*size[t-1,best]; a=min(cash,want)
                if a<want/2*.999: break
                px[best]=O[t,best]*(1+slip[t]); sh[best]=a/px[best]; cash-=a; held[best]=0; last[best]=O[t,best]; npos+=1
        val=0.0
        for s in range(S):
            if sh[s]>0:
                held[s]+=1
                if not np.isnan(C[t,s]):
                    p=-1.0; k2=0
                    if exact:
                        if sl and L[t,s]<=px[s]*.9: p=min(O[t,s],px[s]*.9)*(1-slip[t]); k2=1
                        elif tp and H[t,s]>=px[s]*1.06: p=max(O[t,s],px[s]*1.06); k2=2
                    else:
                        for k in range(6):
                            if use[k]:
                                q=P[t,s,k]
                                if np.isnan(q): nodata+=1; continue
                                g=q/px[s]-1
                                if (sl and g<-.10) or (tp and g>.06): p=q*(1-slip[t]); k2=1 if g<0 else 2; break
                    if p>0: uns+=sh[s]*p; tr[nt,0]=p/px[s]-1; tr[nt,1]=k2; tr[nt,2]=t; tr[nt,3]=s; nt+=1; sh[s]=0; sell[s]=False; continue
                    last[s]=C[t,s]; g=C[t,s]/px[s]-1
                    if exitsig[t,s] or held[s]>=20 or g>.06 or g<-.10: sell[s]=True
                val+=sh[s]*last[s]
        eq[t-t0]=cash+uns+val
    return eq,tr[:nt],nodata
A=lambda *k: np.array([i in k for i in range(6)])
VAR=[('once a day, as now',A(),0,0,0),('once at noon as well',A(2),1,1,0),('10am, noon, 2pm as well',A(0,2,4),1,1,0),('every hour',A(0,1,2,3,4,5),1,1,0),('every hour, stop loss only',A(0,1,2,3,4,5),0,1,0),('every hour, take profit only',A(0,1,2,3,4,5),1,0,0),('exact broker orders',A(),1,1,1)]
def go(P,v,a,b,sc=None):
    t0,t1=span(a,b); return simh(O,H,L,C,P,SC if sc is None else sc,EX,SZ,t0,t1,v[1],bool(v[2]),bool(v[3]),bool(v[4]),COST)
def summ(eq,tr):
    r=tr[:,0]; y=len(eq)/252; return np.array([(eq[-1]**(1/y)-1)*100,np.mean(r>0)*100,r[r>0].mean()*100,r[r<=0].mean()*100,r.min()*100,(eq/np.maximum.accumulate(np.r_[1,eq])[1:]-1).min()*100,len(r)/y,np.sum(r<-.12)/y])
HEAD=f"{'':30s} {'%/yr':>6s} {'win%':>5s} {'avgW':>5s} {'avgL':>5s} {'worst':>6s} {'drop':>5s} {'tr/yr':>5s} {'<-12%/yr':>8s}"
def line(nm,m): return f"{nm:30s} {m[0]:+6.1f} {m[1]:5.1f} {m[2]:+5.1f} {m[3]:+5.1f} {m[4]:+6.1f} {m[5]:+5.0f} {m[6]:5.0f} {m[7]:8.1f}"
def subsets(P,vs,a,b,n=60,drop=.15,seed=5):
    """Same test with a random 15% of stocks removed each time: shows how much of a gap is luck of which three stocks were held."""
    g=np.random.default_rng(seed); out=[]
    for _ in range(n):
        sc=SC.copy(); sc[:,g.random(S)<drop]=np.nan; out.append([summ(*go(P,v,a,b,sc)[:2]) for v in vs])
    return np.array(out)
