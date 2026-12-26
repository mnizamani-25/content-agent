"""What unreliable automation costs: mornings that do not run, an outage of a week, and whether a backup run or orders resting at the broker repair it."""
from ex_core import *
A=lambda **k:k; a,b='2009-06-01','2026-12-21'; t0,t1=span(a,b); g=np.random.default_rng(3)
def rnd(p,seed): r=np.random.default_rng(seed); return r.random(T)<p
def outage(days,every,seed):
    r=np.random.default_rng(seed); z=np.zeros(T,np.bool_); t=t0+int(r.integers(5,every))
    while t<t1: z[t:t+days]=True; t+=int(every*r.uniform(.6,1.4))
    return z
def table(rows,n=120,seed=11):
    r=np.random.default_rng(seed); D=[r.random(S)<.15 for _ in range(n)]
    R=np.array([[summ(*ex(a,b,drop=d,skip=f(k),**v)) for _,f,v in rows] for k,d in enumerate(D)]); show([x[0] for x in rows],R); return R
no=lambda k:NOSKIP; both=A(tpr=.06,slr=.10,tpc=INF,slc=INF); lim=A(tpr=.06,tpc=INF); stop20=A(slr=.20); trail=A(slr=.15)
rows=[('every morning runs (now)',no,A()),('5% of mornings missed (about 1 a month)',lambda k:rnd(.05,k),A()),('10% missed (about 2 a month)',lambda k:rnd(.10,k),A()),('25% missed (more than 1 a week)',lambda k:rnd(.25,k),A()),
 ('50% missed',lambda k:rnd(.5,k),A()),('10% missed, but a backup run catches 9 in 10',lambda k:rnd(.01,k),A()),
 ('a full week down, 4 times a year',lambda k:outage(5,63,k),A()),('two full weeks down, twice a year',lambda k:outage(10,126,k),A()),
 ('week down 4x a year, stop and target rest at broker',lambda k:outage(5,63,k),both),('week down 4x a year, only a -15% stop rests at broker',lambda k:outage(5,63,k),trail)]
R=table(rows)
