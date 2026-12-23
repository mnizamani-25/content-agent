from hr_core import *
mode=sys.argv[1]; real=np.load('hourly.npy').astype(float); G=12
rg=H-L; ok=rg>0; oo=np.where(ok,(O-L)/np.where(ok,rg,1),.5); cc=np.where(ok,(C-L)/np.where(ok,rg,1),.5); cell=(np.clip((oo*G).astype(int),0,G-1)*G+np.clip((cc*G).astype(int),0,G-1))
full=(~np.isnan(real)).all(2)&ok; t_,s_=np.where(full); shape=np.clip((real[t_,s_]-L[t_,s_][:,None])/rg[t_,s_][:,None],0,1); dc=cell[t_,s_]; par=s_%2
DON={(c,p):np.where((dc==c)&(par==p))[0] for c in range(G*G) for p in (0,1)}
def model(seed,a):
    """Give every stock-day the hourly shape of a random real day with a similar open/close position in its range, always taken from a different stock."""
    g=np.random.default_rng(seed); P=np.full((T,S,6),np.nan); t0=span(a,a)[0] if a in dx else span(a,'2026-12-21')[0]; ti,si=np.where(~np.isnan(C)&(np.arange(T)[:,None]>=t0)); c=cell[ti,si]
    for q in range(G*G):
        for p in (0,1):
            m=np.where((c==q)&(si%2==p))[0]; d=DON[(q,1-p)]
            if len(d)==0: d=np.where(dc//G==q//G)[0]
            if len(m): P[ti[m],si[m]]=L[ti[m],si[m]][:,None]+shape[g.choice(d,len(m))]*rg[ti[m],si[m]][:,None]
    return P
dx={str(d):i for i,d in enumerate(dates)}
@njit(cache=True)
def allsig(O,H,L,C,P,SC,exitsig,t0,t1,use,tp,sl,exact,slip,T,S):
    out=np.full((400000,2),np.nan); n=0
    for t in range(t0,t1):
        for s in range(S):
            if np.isnan(SC[t,s]) or np.isnan(O[t+1,s]): continue
            sp=slip[t]; px=O[t+1,s]*(1+sp); r=np.nan
            for h in range(1,21):
                d=t+h
                if d>=T-1 or np.isnan(C[d,s]): break
                if exact:
                    if sl and L[d,s]<=px*.9: r=min(O[d,s],px*.9)*(1-sp)/px-1; break
                    if tp and H[d,s]>=px*1.06: r=max(O[d,s],px*1.06)/px-1; break
                hit=False
                for k in range(6):
                    if use[k]:
                        g=P[d,s,k]/px-1
                        if (sl and g<-.10) or (tp and g>.06): r=P[d,s,k]*(1-sp)/px-1; hit=True; break
                if hit: break
                g=C[d,s]/px-1
                if exitsig[d,s] or h>=20 or g>.06 or g<-.10: r=O[d+1,s]*(1-sp)/px-1; break
            out[n,0]=t; out[n,1]=r; n+=1
    return out[:n]
VS=[VAR[i] for i in (0,2,3,4,5,6)]
def table(per,seeds,subs):
    for a,b in per:
        acc={v[0]:[] for v in VS}; sig={v[0]:[] for v in VS}; sb=[]; t0,t1=span(a,b)
        for sd in seeds:
            P=model(sd,a)
            for v in VS:
                acc[v[0]].append(summ(*go(P,v,a,b)[:2]))
                if sd<seeds[0]+2: sig[v[0]].append(allsig(O,H,L,C,P,SC,EX,t0-1,t1-21,v[1],bool(v[2]),bool(v[3]),bool(v[4]),COST,T,S))
            sb.append(subsets(P,VS,a,b,n=subs,seed=100+sd))
        sb=np.concatenate(sb); print(f'\n{a[:4]}-{b[:4]}: modelled hours, average of {len(seeds)} versions; "beats now" from {len(sb)} reruns without 15% of stocks'); print(HEAD); base=sig[VS[0][0]][0]
        for i,v in enumerate(VS):
            x=np.nanmean([q[:,1] for q in sig[v[0]]],0); d=x-base[:,1]; k=~np.isnan(d); d=d[k]; wk=((base[k,0]-t0+1)//10).astype(int); blk=np.bincount(wk,d-d.mean()); se=np.sqrt((blk**2).sum())/len(d); f=sig[v[0]][0][:,1]
            print(line(v[0],np.mean(acc[v[0]],0)),f"| reruns {sb[:,i,0].mean():+.1f}%/yr, beats now {np.mean(sb[:,i,0]>sb[:,0,0])*100:.0f}% | all {len(d)} signals: {np.nanmean(x)*100:+.2f}% a trade, vs now {d.mean()*100:+.2f} (+/-{1.96*se*100:.2f}), lost >12%: {np.nanmean(f<-.12)*100:.1f}%")
PER={'check':('2025-12-22','2026-12-21'),'p1':('2009-06-01','2014-12-31'),'p2':('2015-01-02','2019-12-31'),'p3':('2020-01-02','2025-12-19')}
if mode in PER: table([PER[mode]],range(8 if mode=='check' else 3),8 if mode=='check' else 10)
else:                                                    # long reruns only: portfolio, 2009-2026
    sd=int(mode[1:]); P=model(sd,'2009-06-01'); sb=subsets(P,VS,'2009-06-01','2026-12-21',n=30,seed=300+sd); np.save(f'sb{sd}.npy',sb); print('saved',sb.shape)
