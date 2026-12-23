"""Real earnings dates (Robinhood calendar). Does it pay to skip dips right after, or right before, an earnings report?"""
from id_feat import *
import json,glob,os
ds=[str(d)[:10] for d in dates]; ix={s:i for i,s in enumerate(map(str,syms))}; R=np.zeros((T,S),bool); cov=np.zeros((T,S),bool); seen=set()
for f in glob.glob(os.environ['EARNINGS_FILES']):
    r=json.load(open(f))['data']['results']
    for x in r:
        s=ix.get(x['symbol']); d=x['report']['date']
        if s is None or (s,d) in seen: continue
        seen.add((s,d)); k=int(np.searchsorted(ds,d)); k+=1 if (k<T and ds[k]==d and x['report']['timing']=='pm') else 0
        if k<T: R[k,s]=True
yrs=np.array([d[:4] for d in ds])
for y in np.unique(yrs):
    i=yrs==y; ok=R[i].sum(0)>=3
    if ok.sum()>100: cov[np.ix_(np.where(i)[0],np.where(ok)[0])]=True; print(y,'stocks with at least 3 known report dates:',ok.sum(),end=' | ')
big=np.abs(m['ret1'])/m['vol20']; print('\ncheck: average size of the move on report days %.1f times normal, other days %.1f'%(np.nanmean(big[R&cov]),np.nanmean(big[~R&cov])))
def fwd(x,n):
    r=np.zeros((T,S),bool)
    for k in range(1,n+1): r[:-k]|=x[k:]
    return r
after=anyin(R,5); hold=fwd(R,6)&~fwd(R,1); b5=fwd(R,5); b10=fwd(R,10); E=allev(); E=E[cov[E[:,0].astype(int),E[:,1].astype(int)]]; y=E[:,2]*100; ti,si=E[:,0].astype(int),E[:,1].astype(int); print(len(E),'trades with known dates; all: avg %+.2f%%, won %.0f%%, lost over 12%%: %.1f%%'%(y.mean(),(y>0).mean()*100,(y<-12).mean()*100))
for n,mk in (('report in the last 5 days (dip may be bad news)',after),('report due within 5 days',b5),('report lands in our first 5 days of holding',hold),('report due within 10 days',b10),('report 6 to 10 days away',b10&~b5),('no report 5 days either side',~(after|b5))):
    k=mk[ti,si]; r=diff(E,mk,0,T); print(f'{n:50s} {k.mean()*100:3.0f}% of trades  avg {y[k].mean():+.2f} against {y[~k].mean():+.2f} (t {r[5]:+.1f})  won {(y[k]>0).mean()*100:.0f}% / {(y[~k]>0).mean()*100:.0f}%  lost over 12%: {(y[k]<-12).mean()*100:.1f}% / {(y[~k]<-12).mean()*100:.1f}%')
c=lambda bad:dict(cand=cands(np.where(bad&cov,np.nan,SC)))
bench([('live',{}),('skip 5 days after a report',c(after)),('skip when a report is due in 5 days',c(b5)),('skip when it lands in our first 5 days',c(hold)),('skip when a report is due in 10 days',c(b10)),('skip both sides',c(after|b5))],n=40,periods=(('2018-01-02','2018-12-31'),('2021-01-04','2024-12-31')))
