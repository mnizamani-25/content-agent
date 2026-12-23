"""One check a day, but WHEN? Morning after the close (now) against shortly before the close (3:45pm: decide and trade the same afternoon)."""
from ex_core import *
@njit(cache=True)
def simp(O,C,cand,drop,exitsig,size,t0,t1,sellc,buyc,skip,slip,tpc=.06,slc=.10,maxhold=20):
    cash,uns=1.0,0.0; ps=np.full(3,-1); sh=np.zeros(3); px=np.zeros(3); held=np.zeros(3,np.int64); last=np.zeros(3); why=np.zeros(3,np.int64)
    n=t1-t0+1; eq=np.zeros(n); tr=np.zeros((9000,5)); nt=0
    for t in range(t0,t1+1):
        cash+=uns; uns=0.0
        for part in range(2):                      # 0 = morning, 1 = shortly before the close
            val=0.0; npos=0
            for i in range(3):
                if ps[i]>=0:
                    if part==1 and not np.isnan(C[t,ps[i]]): last[i]=C[t,ps[i]]
                    val+=sh[i]*last[i]; npos+=1
            eqo=cash+uns+val; P=O if part==0 else C
            if part==1:
                for i in range(3):
                    s=ps[i]
                    if s>=0 and not np.isnan(C[t,s]):
                        held[i]+=1; g=C[t,s]/px[i]-1; w=3 if (exitsig[t,s] or held[i]>=maxhold) else 1 if g>tpc else 2 if g<-slc else 0
                        if w>0: why[i]=w
            if skip[t] and part==(1 if buyc else 0): continue
            if part==(1 if sellc else 0):
                for i in range(3):
                    s=ps[i]
                    if s>=0 and why[i]>0 and not np.isnan(P[t,s]):
                        p=P[t,s]*(1-slip[t]); uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; tr[nt,1]=why[i]; tr[nt,2]=t; tr[nt,3]=s; tr[nt,4]=held[i]; nt+=1; ps[i]=-1; why[i]=0; npos-=1
            if part==(1 if buyc else 0) and t-1+buyc>=t0:
                q=t if buyc else t-1
                for j in range(cand.shape[1]):
                    if npos>=3: break
                    s=cand[q,j]
                    if s<0: break
                    if drop[s] or np.isnan(P[t,s]) or s==ps[0] or s==ps[1] or s==ps[2]: continue
                    want=eqo/3*size[q,s]; a=min(cash,want)
                    if a<want/2*.999: break
                    i=0
                    while ps[i]>=0: i+=1
                    ps[i]=s; px[i]=P[t,s]*(1+slip[t]); sh[i]=a/px[i]; cash-=a; held[i]=0; last[i]=P[t,s]; why[i]=0; npos+=1
        val=0.0
        for i in range(3):
            if ps[i]>=0: val+=sh[i]*last[i]
        eq[t-t0]=cash+uns+val
    return eq,tr[:nt]
def pm(a,b,sellc=0,buyc=0,drop=NODROP,skip=NOSKIP,cand=CAND,exitsig=EX,slip=COST):
    t0,t1=span(a,b); return simp(O,C,cand,drop,exitsig,SZ,t0,t1,sellc,buyc,skip,slip)
def rr(vs,a,b,n=150,drop=.15,seed=11):
    g=np.random.default_rng(seed); D=[g.random(S)<drop for _ in range(n)]; return np.array([[summ(*pm(a,b,drop=d,**v)) for v in vs] for d in D])
if __name__=='__main__':
    A=lambda **k:k; a,b='2009-06-01','2026-12-21'; x=ex(a,b); y=pm(a,b); print('same as main engine',abs(x[0][-1]/y[0][-1]-1)<1e-9,len(x[1]),len(y[1]))
    V=[('now: decide on the close, trade next morning',A()),('sell just before the close, buy next morning',A(sellc=1)),('buy just before the close, sell next morning',A(buyc=1)),('both just before the close',A(sellc=1,buyc=1))]
    for p in ((a,b),(a,'2017-12-29'),('2018-01-02',b),('2023-01-03',b)): print('\n',p); show([v[0] for v in V],rr([v[1] for v in V],*p))
    e0,e1=(pm(a,b,**V[k][1])[0] for k in (0,3)); t0,t1=span(a,b); yr=np.array([str(d)[:4] for d in dates[t0:t1+1]]); print('\nyear by year, all stocks: now / both before the close')
    for z in sorted(set(yr)):
        i=np.where(yr==z)[0]; f=lambda e:(e[i[-1]]/(e[i[0]-1] if i[0]>0 else 1)-1)*100; print(z,'%+6.1f %+6.1f'%(f(e0),f(e1)))
