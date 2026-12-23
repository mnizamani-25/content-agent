"""2009-2026 with modelled hours. Usage: ck_long.py check (last year: model against the real hours) | signals 1..3 | account 1..4 | sum"""
from ck_core import *
mode=sys.argv[1]; b='2026-12-21'
V=[('now: once a day',var(()))]
for sd,nm in (('both','both lines'),('profit','profit only'),('loss','loss only'),('all','both + bounce')): V+=[(f'{n}, {nm}',var(ks,sd)) for n,ks in list(PLAN.items())[1:]]
V+=[('4 a day incl. live price at 9:41, both',var((3,5,6),'both',True)),('4 a day incl. live price at 9:41, profit',var((3,5,6),'profit',True)),('only 9:41, live price too, both',var((),'both',True)),('only 9:41, live price too, profit',var((),'profit',True))]
if mode=='check':
    a='2025-12-22'; real=np.load(HOURLY).astype(np.float32); base=sg(real,V[0][1],a,b); D=[]
    for sd in range(6): P=model(50+sd,a); D.append([paired(sg(P,v,a,b)[:,2],base[:,2],base[:,0])[0] for _,v in V])
    D=np.array(D); print('gap to once a day, % a trade: real hours | modelled (average of 6 versions, spread)')
    for i,(n,v) in enumerate(V): print(f"{n:42s} {paired(sg(real,v,a,b)[:,2],base[:,2],base[:,0])[0]:+.2f} | {D[:,i].mean():+.2f} ({D[:,i].std():.2f})")
elif mode=='sum':
    import glob
    A_=[np.load(f) for f in sorted(glob.glob(OUT_+'acc*.npz'))]; G_=[np.load(f) for f in sorted(glob.glob(OUT_+'sig*.npz'))]; N=list(A_[0]['n']); W_=[np.concatenate([z[f'w{i}'] for z in A_]) for i in range(4)]; Pp=np.concatenate([z['p0'] for z in A_]); t=G_[0]['t']; r=np.nanmean([z['r'] for z in G_],0); h=np.mean([z['h'].astype(float) for z in G_],0); ok=~np.isnan(r).any(0)
    f_=lambda R,i: f"{R[:,i,0].mean():+5.1f} {R[:,i,1].mean():3.0f} {R[:,i,5].mean():4.0f} {np.mean(R[:,i,0]>R[:,0,0])*100:4.0f}%"
    print(len(W_[0]),'reruns without a random 15% of stocks (4 hour models);',ok.sum(),'signals (average of 3 hour models)')
    print(f"{'':42s} | {'2009-2026: %/yr win drop better':>32s} <-12%/yr | {'2009-2017':>21s} | {'2018-2026':>21s} | {'last 5 years':>21s} | {'bot list 2009-2026':>21s} | each signal: avg win lost>12%  vs now (t)  2009-17 (t)  2018-26 (t)")
    a1=t<span('2018-01-02','2018-01-03')[0]
    for i,n in enumerate(N):
        x=r[i]; d=paired(x[ok],r[0][ok],t[ok]); d1=paired(x[ok&a1],r[0][ok&a1],t[ok&a1]); d2=paired(x[ok&~a1],r[0][ok&~a1],t[ok&~a1]); f=G_[0]['r'][i][ok]
        print(f"{n:42s} | {f_(W_[0],i):>32s} {W_[0][:,i,7].mean():8.1f} | {f_(W_[1],i):>21s} | {f_(W_[2],i):>21s} | {f_(W_[3],i):>21s} | {f_(Pp,i):>21s} | {f.mean()*100:+.2f} {np.mean(f>0)*100:3.0f} {np.mean(f<-.12)*100:4.1f}%   {d[0]:+.2f} ({d[1]:+.1f})  {d1[0]:+.2f} ({d1[1]:+.1f})  {d2[0]:+.2f} ({d2[1]:+.1f})")
else:
    sd=int(sys.argv[2]); a='2009-06-01'; P=model(sd,a)
    if mode=='signals':
        X=[sg(P,v,a,b) for _,v in V]; np.savez(OUT_+f'sig{sd}.npz',t=X[0][:,0],r=np.array([x[:,2] for x in X]).astype(np.float32),h=np.array([x[:,3] for x in X]).astype(np.int8),n=np.array([n for n,_ in V]))
    else:
        VV=[v for _,v in V]; W_=[('2009-06-01',b),('2009-06-01','2017-12-29'),('2018-01-02',b),('2021-12-22',b)]
        np.savez(OUT_+f'acc{sd}.npz',n=np.array([n for n,_ in V]),**{f'w{i}':rr(P,VV,*w,n=16,seed=400+sd) for i,w in enumerate(W_)},**{f'p{i}':rr(P,VV,*w,n=10,seed=500+sd,keep=INPOOL) for i,w in enumerate(W_[:1])})
    print('saved',mode,sd)
