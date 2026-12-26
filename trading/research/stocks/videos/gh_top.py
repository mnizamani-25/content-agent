"""Pick formulas on 2009-17 only, then look at 2018-26. python3 gh_top.py list | acct"""
import pickle,glob,sys,numpy as np
R=[];K=[]
for f in sorted(glob.glob('gh_*.pkl')): a,b=pickle.load(open(f,'rb')); R+=a; K+=b
nm=[r[0] for r in R]; X=np.array([r[1:9] for r in R],float)      # ic,t per half: picks (0-3), pool (4-7)
def show():
    print(len(R),'scored,',len(K),'skipped:',[k[0]+' ('+k[1]+')' for k in K])
    for g,o in(('live picks',0),('whole pool',4)):
        t1,t2=X[:,o+1],X[:,o+3]; ok=np.isfinite(t1)&np.isfinite(t2); s=ok&(abs(t1)>2); s3=ok&(abs(t1)>3)
        print(f'{g}: {ok.sum()} usable | past |t|>2 in 2009-17: {s.sum()} (luck alone about {ok.sum()*.0455:.0f}) | of those same direction later: {(np.sign(t1)==np.sign(t2))[s].sum()}, and |t|>2 again: {((np.sign(t1)==np.sign(t2))&(abs(t2)>2))[s].sum()} | |t|>3 first: {s3.sum()}, again >2: {((np.sign(t1)==np.sign(t2))&(abs(t2)>2))[s3].sum()} | link between halves {np.corrcoef(X[ok,o],X[ok,o+2])[0,1]:.2f}')
        for i in np.argsort(-np.where(ok,abs(t1),0))[:16]: print(f'   {nm[i]:26s} 2009-17 IC {X[i,o]:+.3f} t {X[i,o+1]:+.1f} | 2018-26 IC {X[i,o+2]:+.3f} t {X[i,o+3]:+.1f}')
if __name__=='__main__' and sys.argv[1]=='list': show()
if __name__=='__main__' and sys.argv[1]=='acct':
    from yt_core import *
    import gh_calc as G,pandas as pd
    t0=span('2008-01-02','2008-12-31')[0]; P=G.panel(*(q[t0:] for q in (O,H,L,C,V))); FF=dict(G.FILES)
    def fac(i,o): 
        W=np.full((T,S),nan); W[t0:]=np.sign(X[i,o])*G.formula(FF[nm[i]],P).to_numpy(); return pct(np.where(LIVE_ON,W,nan),LIVE_ON)
    base=pct(np.where(LIVE_ON,SC,nan),LIVE_ON); V_=[('live rule',{})]
    def cd(x): return cands(np.where(LIVE_ON,np.nan_to_num(x,nan=0.),nan))
    for o,g in((0,'picks'),(4,'pool')):
        ok=np.isfinite(X[:,o+1]); order=np.argsort(-np.where(ok,abs(X[:,o+1]),0)); chosen=[]; got=[]
        for i in order:
            f=fac(i,o); y=np.nan_to_num(f[LIVE_ON],nan=.5)
            if all(abs(np.corrcoef(y,z)[0,1])<.7 for z in got): chosen.append((i,f)); got.append(y)
            if len(chosen)==6: break
        for i,f in chosen: V_.append((f'{nm[i]} ({g}) half weight',dict(cand=cd(base+.5*f)))); 
        for i,f in chosen[:3]: V_.append((f'{nm[i]} ({g}) alone',dict(cand=cd(f))))
        mix=np.nanmean([f for _,f in chosen],0); V_+= [(f'six {g} formulas mixed, half weight',dict(cand=cd(base+.5*pct(np.where(LIVE_ON,mix,nan),LIVE_ON)))),(f'six {g} formulas mixed, alone',dict(cand=cd(mix)))]
    bench(V_,n=40)
