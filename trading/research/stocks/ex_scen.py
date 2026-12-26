"""What happens when a stock crosses a line: closes past it, or only touches it during the day. Then: would looking again at the open help?"""
from ex_core import *
E=events(); r,w,g,up,dn,h,op=E[:,1:].T
print(f'{len(r)} trades (every stock that passed, every day, 2009-2026), {np.mean(r>0)*100:.1f}% won, average {r.mean()*100:+.2f}%')
for k,nm in ((3,'bounced (2-day RSI over 90)'),(1,'closed over +6%'),(2,'closed under -10%'),(4,'20-day limit')): m=w==k; print(f'  sold because {nm:28s} {m.mean()*100:5.1f}%  average result {r[m].mean()*100:+.1f}%')
m=g>.06; print(f'CLOSED OVER +6% ({m.sum()}): close {g[m].mean()*100:+.1f}% on average, sold next morning at {r[m].mean()*100:+.1f}%; under +6% {np.mean(r[m]<.06)*100:.0f}%, under +3% {np.mean(r[m]<.03)*100:.1f}%, at a loss {np.mean(r[m]<0)*100:.1f}%')
m=g<-.10; print(f'CLOSED UNDER -10% ({m.sum()}): close {g[m].mean()*100:+.1f}% on average, sold next morning at {r[m].mean()*100:+.1f}%; opened back above -10% {np.mean(op[m]>-.10)*100:.0f}%, worse than -12% {np.mean(r[m]<-.12)*100:.0f}%, -15% {np.mean(r[m]<-.15)*100:.0f}%, -20% {np.mean(r[m]<-.20)*100:.1f}%')
m=up>0; print(f'TOUCHED +6% BUT CLOSED LOWER, not sold: {m.mean()*100:.1f}% of trades; ended at {r[m].mean()*100:+.1f}% on average, {np.mean(r[m]>0)*100:.0f}% still won, {np.mean(r[m]>=.06)*100:.0f}% later sold at +6% or more, {np.mean(r[m]<-.10)*100:.0f}% later lost over 10%')
m=dn>0; print(f'TOUCHED -10% BUT CLOSED HIGHER, not sold: {m.mean()*100:.1f}% of trades; ended at {r[m].mean()*100:+.1f}% on average, {np.mean(r[m]>-.10)*100:.0f}% did better than -10%, {np.mean(r[m]>0)*100:.0f}% turned into a win')
A=lambda **k:k
V=[('now',A()),('winner: look again at the open, keep if under +6%',A(retp=True,sticky=False)),('loser: look again at the open, keep if above -10%',A(resl=True,sticky=False)),('both: look again at the open',A(retp=True,resl=True,sticky=False)),
 ('take profit +6% rests at the broker',A(tpr=.06,tpc=INF)),('stop -10% rests at the broker',A(slr=.10,slc=INF)),('both rest at the broker',A(tpr=.06,slr=.10,tpc=INF,slc=INF))]
for p in (('2009-06-01','2026-12-21'),('2009-06-01','2017-12-29'),('2018-01-02','2026-12-21')): print('\n',p); show([v[0] for v in V],reruns([v[1] for v in V],*p,n=150))
