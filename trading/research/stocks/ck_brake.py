"""Could the extra looks be useful in another way? A looser line that only the day looks use (emergency brake, or a big-spike profit taker). Usage: ck_brake.py real | 1..4 (hour model) | sum | why"""
from ck_core import *
@njit(cache=True)
def sigb(O,C,P,SC,exitsig,t0,t1,use,up,dn,tpc,slc,slip,maxhold):
    T,S=C.shape; out=np.full((400000,3),np.nan); n=0
    for t in range(t0,t1):
        for s in range(S):
            if np.isnan(SC[t,s]) or np.isnan(O[t+1,s]): continue
            sp=slip[t]; px=O[t+1,s]*(1+sp); r=np.nan; hitk=0
            for h in range(1,maxhold+1):
                d=t+h
                if d>=T-1 or np.isnan(C[d,s]): break
                for k in range(1,7):
                    if use[k] and not np.isnan(P[d,s,k-1]):
                        g=P[d,s,k-1]/px-1
                        if g>up or g<-dn: r=P[d,s,k-1]*(1-sp)/px-1; hitk=1; break
                if hitk: break
                g=C[d,s]/px-1
                if exitsig[d,s] or h>=maxhold or g>tpc or g<-slc: r=O[d+1,s]*(1-sp)/px-1; break
            out[n,0]=t; out[n,1]=r; out[n,2]=hitk; n+=1
    return out[:n]
@njit(cache=True)
def simb(O,C,P,cand,drop,exitsig,size,t0,t1,use,up,dn,tpc,slc,slip,maxhold):
    cash,uns=1.0,0.0; ps=np.full(3,-1); sh=np.zeros(3); px=np.zeros(3); held=np.zeros(3,np.int64); last=np.zeros(3); why=np.zeros(3,np.int64); n=t1-t0+1; eq=np.zeros(n); tr=np.zeros((8000,2)); nt=0
    for t in range(t0,t1+1):
        cash+=uns; uns=0.0; val=0.0; npos=0
        for i in range(3):
            if ps[i]>=0: val+=sh[i]*last[i]; npos+=1
        eqo=cash+val
        for i in range(3):
            s=ps[i]
            if s>=0 and why[i]>0 and not np.isnan(O[t,s]): p=O[t,s]*(1-slip[t]); uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; nt+=1; ps[i]=-1; why[i]=0; npos-=1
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
                p=-1.0
                for k in range(1,7):
                    if use[k] and not np.isnan(P[t,s,k-1]):
                        g=P[t,s,k-1]/px[i]-1
                        if g>up or g<-dn: p=P[t,s,k-1]*(1-slip[t]); break
                if p>0: uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; tr[nt,1]=1; nt+=1; ps[i]=-1; why[i]=0; continue
                last[i]=C[t,s]; g=C[t,s]/px[i]-1
                if exitsig[t,s] or held[i]>=maxhold or g>tpc or g<-slc: why[i]=1
            val+=sh[i]*last[i]
        eq[t-t0]=cash+uns+val
    return eq,tr[:nt]
I_=99.
V=[('now: once a day',(),I_,I_)]+[(f'3 more looks, sell only at -{x*100:g}% or worse',(3,5,6),I_,x) for x in (.08,.10,.12,.15,.20,.25)]+[(f'3 more looks, sell only at +{x*100:g}% or better',(3,5,6),x,I_) for x in (.04,.06,.08,.10,.15)]+[(f'one look at {w}, both lines',(k,),.04,.10) for k,w in ((1,'10am'),(2,'11am'),(3,'noon'),(4,'1pm'),(5,'2pm'),(6,'3pm'))]
b='2026-12-21'
m_=sys.argv[1]
if m_ not in ('sum','why'):
    a='2025-12-22' if m_=='real' else '2009-06-01'; P=np.load(HOURLY).astype(np.float32) if m_=='real' else model(int(m_),a); t0,t1=span(a,b); g=np.random.default_rng(700+(0 if m_=='real' else int(m_))); D=[g.random(S)<.15 for _ in range(60 if m_=='real' else 16)]
    X=[sigb(O,C,P,SC,EX,t0-1,t1-21,fl(k),u,d,.04,.10,COST,20) for _,k,u,d in V]
    A_={}
    for nm,(aa,bb) in ({'w0':(a,b)} if m_=='real' else {'w0':(a,b),'w1':('2009-06-01','2017-12-29'),'w2':('2018-01-02',b)}).items():
        q0,q1=span(aa,bb); A_[nm]=np.array([[summ(*simb(O,C,P,CAND,d,EX,SZ,q0,q1,fl(k),u,dn,.04,.10,COST,20)) for _,k,u,dn in V] for d in D])
    np.savez(OUT_+f'brk_{m_}.npz',t=X[0][:,0],r=np.array([x[:,1] for x in X]),k=np.array([np.nanmean(x[:,2]) for x in X]),n=np.array([v[0] for v in V]),**A_); print('saved',m_)
if m_=='sum':
    import glob
    R=np.load(OUT_+'brk_real.npz'); Z=[np.load(OUT_+f'brk_{i}.npz') for i in (1,2,3,4)]; t=Z[0]['t']; r=np.nanmean([z['r'] for z in Z],0); ok=~np.isnan(r).any(0); a1=t<span('2018-01-02','2018-01-03')[0]; W_=[np.concatenate([z[w] for z in Z]) for w in ('w0','w1','w2')]; f_=lambda R,i: f"{R[:,i,0].mean():+5.1f} {R[:,i,1].mean():3.0f} {R[:,i,5].mean():4.0f} {np.mean(R[:,i,0]>R[:,0,0])*100:4.0f}%"
    print(f"{'':44s} | {'2009-26 %/yr win drop better':>28s} | {'2009-17':>20s} | {'2018-26':>20s} | {'last year, real hours':>21s} | used in  worst trade | each signal vs now, %: 2009-17 (t)  2018-26 (t)  last year real (t)")
    for i,n in enumerate(Z[0]['n']):
        d1=paired(r[i][ok&a1],r[0][ok&a1],t[ok&a1]); d2=paired(r[i][ok&~a1],r[0][ok&~a1],t[ok&~a1]); q=~np.isnan(R['r']).any(0); d3=paired(R['r'][i][q],R['r'][0][q],R['t'][q])
        print(f"{n:44s} | {f_(W_[0],i):>28s} | {f_(W_[1],i):>20s} | {f_(W_[2],i):>20s} | {f_(R['w0'],i):>21s} | {np.mean([z['k'][i] for z in Z])*100:5.1f}%  {W_[0][:,i,4].mean():6.1f}%  | {d1[0]:+.2f} ({d1[1]:+.1f})   {d2[0]:+.2f} ({d2[1]:+.1f})   {d3[0]:+.2f} ({d3[1]:+.1f})")
if m_=='why':      # what happens to the trades a day look would have sold, if the bot waits as it does now?
    R=np.load(OUT_+'brk_real.npz'); Z=[np.load(OUT_+f'brk_{i}.npz') for i in (1,2,3,4)]; N=list(Z[0]['n'])
    for lab,src in (('2009-2026, modelled hours',Z),('last year, real hours',[R])):
        for n in ('3 more looks, sell only at +4% or better','3 more looks, sell only at -10% or worse','3 more looks, sell only at -15% or worse'):
            i=N.index(n); now=np.concatenate([z['r'][0] for z in src]); x=np.concatenate([z['r'][i] for z in src]); k=~np.isnan(now)&~np.isnan(x)&(np.abs(now-x)>1e-9); d=now[k]-x[k]
            print(f"{lab}: {n:42s} touches {k.sum()/np.sum(~np.isnan(now))*100:4.1f}% of trades | sold on the spot {x[k].mean()*100:+.2f}%, waiting as now {now[k].mean()*100:+.2f}% | waiting was better in {np.mean(d>0)*100:.0f}%")
