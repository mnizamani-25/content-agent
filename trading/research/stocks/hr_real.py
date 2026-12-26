from hr_core import *
P=np.load('hourly.npy').astype(float); a,b='2025-12-22','2026-12-21'
m,o=run(dict(exit='rsi90',maxhold=20,take=.06,stop=.10,maxpos=3,guard='none',vsize=.02),W,a,b,sc=SC,raw=True); print('matches main engine:',abs(go(P,VAR[0],a,b)[0][-1]/o[0][-1]-1)<1e-9)
print('REAL hourly prices, one year'); print(HEAD)
for v in VAR: r=go(P,v,a,b); print(line(v[0],summ(*r[:2])),'| no price for a check:',r[2],'| trades',len(r[1]),'day stops',int((r[1][:,1]==1).sum()),'day profits',int((r[1][:,1]==2).sum()))
R=subsets(P,VAR,a,b); print('60 reruns, each without a random 15% of stocks: average'); print(HEAD)
for i,v in enumerate(VAR): print(line(v[0],R[:,i].mean(0)),'| beats now in %.0f%% of reruns'%(np.mean(R[:,i,0]>R[:,0,0])*100))
# every stock that passed on every day, as its own trade (not limited to three positions)
t0,t1=span(a,b)
@njit(cache=True)
def single(O,H,L,C,P,exitsig,t,s,use,tp,sl,exact,sp,T):
    px=O[t,s]*(1+sp); 
    for h in range(1,21):
        d=t+h-1
        if d>=T or np.isnan(C[d,s]): return np.nan,h
        if exact:
            if sl and L[d,s]<=px*.9: return min(O[d,s],px*.9)*(1-sp)/px-1,h
            if tp and H[d,s]>=px*1.06: return max(O[d,s],px*1.06)/px-1,h
        for k in range(6):
            if use[k] and not np.isnan(P[d,s,k]):
                g=P[d,s,k]/px-1
                if (sl and g<-.10) or (tp and g>.06): return P[d,s,k]*(1-sp)/px-1,h
        g=C[d,s]/px-1
        if exitsig[d,s] or h>=20 or g>.06 or g<-.10:
            return (O[d+1,s]*(1-sp)/px-1 if d+1<T and not np.isnan(O[d+1,s]) else np.nan),h
    return np.nan,20
tr={v[0]:[] for v in VAR}; day=[]
for t in range(t0-1,t1-21):
    for s in np.where(~np.isnan(SC[t]))[0]:
        if np.isnan(O[t+1,s]): continue
        x=[single(O,H,L,C,P,EX,t+1,s,v[1],bool(v[2]),bool(v[3]),bool(v[4]),.0005,T)[0] for v in VAR]
        if not np.isnan(x).any(): day.append(t); [tr[v[0]].append(q) for v,q in zip(VAR,x)]
day=np.array(day); print(f'every passing stock as its own trade: {len(day)} trades'); base=np.array(tr[VAR[0][0]])
for v in VAR:
    x=np.array(tr[v[0]]); d=x-base; wk=(day-day.min())//10; blk=np.array([d[wk==w].sum() for w in np.unique(wk)]); se=np.sqrt(((blk-blk.mean())**2).sum())/len(d)
    print(f"{v[0]:30s} avg {x.mean()*100:+.2f}%  win {np.mean(x>0)*100:.1f}%  avg loss {x[x<=0].mean()*100:+.1f}%  worst {x.min()*100:+.0f}%  lost >12%: {np.mean(x<-.12)*100:.1f}%  | vs now {d.mean()*100:+.2f}% a trade (+/- {1.96*se*100:.2f})")
