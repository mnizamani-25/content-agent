"""Is the looser dip better than luck? Same months reshuffled in blocks for both rules, a walk-forward choice of the limit, and the range one account could see."""
from yt_dip import *
KS=(30,40,50,60,70); CD=[gate(r2<k) for k in KS]; p=('2009-01-02','2026-12-21'); lo,hi=span(*p); r=np.random.default_rng(404); D=[r.random(S)<.15 for _ in range(60)]
def daily(c): return np.mean([np.diff(np.log(g(*p,drop=d,cand=c)[0]),prepend=0) for d in D],0)
Z=np.array([daily(c) for c in CD]); n=Z.shape[1]; yr=np.array([str(d)[:4] for d in dates[lo:hi+1]])
idx=np.array([(np.arange(n//63+1)*0+r.integers(0,n,n//63+1))[:,None]+np.arange(63) for _ in range(4000)]).reshape(4000,-1)[:,:n]%n
for h,(a,b) in (('all years',('2009','2026')),('without 2026',('2009','2025'))):
    k=(yr>=a)&(yr<=b); print(h)
    for i in range(1,5):
        d=(Z[i]-Z[0])*k; m_=d[idx].sum(1)/k[idx].sum(1)*25200; print(f'  limit {KS[i]} minus live: {d.sum()/k.sum()*25200:+.1f} points a year, 95% range {np.percentile(m_,2.5):+.1f} to {np.percentile(m_,97.5):+.1f}, chance it is not better {np.mean(m_<=0)*100:.0f}%')
ys=sorted(set(yr)); wf=np.concatenate([Z[np.argmax([Z[i][yr<y].sum() for i in range(5)])][yr==y] for y in ys[5:]]); lv=Z[0][yr>=ys[5]]
print('walk-forward from',ys[5],': picks each year',[KS[int(np.argmax([Z[i][yr<y].sum() for i in range(5)]))] for y in ys[5:]],f'| {(np.exp(wf.mean()*252)-1)*100:+.1f}%/yr vs live {(np.exp(lv.mean()*252)-1)*100:+.1f}%')
x=np.diff(np.log(g(*p)[0]),prepend=0); ix=(r.integers(0,n,(4000,4))[:,:,None]+np.arange(63)).reshape(4000,-1)%n; q=(np.exp(x[ix].sum(1))-1)*100; print('live rule, one random year: 5% / middle / 95%:',np.percentile(q,[5,50,95]).round(0),'losing years',round(np.mean(q<0)*100),'%')
