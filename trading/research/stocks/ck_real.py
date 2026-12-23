"""Real hourly prices, Dec 22 2025 to Dec 21 2026: how many looks a day, and what the looks may do."""
from ck_core import *
P=np.load(HOURLY).astype(np.float32); a,b='2025-12-22','2026-12-21'
V=[('now: once a day',var(()))]
for sd,nm in (('both','both lines'),('profit','profit line only'),('loss','loss line only'),('all','both lines + bounce')):
    V+=[(f'{n}, {nm}',var(ks,sd)) for n,ks in list(PLAN.items())[1:]]
V+=[('4 a day incl. live price at 9:41, both lines',var((3,5,6),'both',True)),('4 a day incl. live price at 9:41, profit only',var((3,5,6),'profit',True)),('only the 9:41 run, live price too, both',var((),'both',True)),('only the 9:41 run, live price too, profit',var((),'profit',True))]
base=sg(P,V[0][1],a,b); print(len(base),'signals'); R=rr(P,[v for _,v in V],a,b,n=100); Q=rr(P,[v for _,v in V],a,b,n=60,keep=INPOOL)
print(f"{'':48s} |  one run: %/yr win%  drop | 100 reruns: %/yr  win%  drop <-12% better | the bot's 161 stocks: %/yr win% better | every signal: avg   win%  vs now (t)  days held")
for i,(n,v) in enumerate(V):
    e,tr,nd=go2(P,v,a,b); s=summ(e,tr); q=R[:,i].mean(0); z=Q[:,i].mean(0); x=sg(P,v,a,b); d,t=paired(x[:,2],base[:,2],base[:,0]); f=x[:,2][~np.isnan(x[:,2])]
    print(f"{n:48s} |          {s[0]:+6.1f} {s[1]:4.0f}  {s[5]:4.0f} |           {q[0]:+6.1f}  {q[1]:4.0f}  {q[5]:4.0f}  {q[7]:4.1f}   {np.mean(R[:,i,0]>R[:,0,0])*100:3.0f}% |                     {z[0]:+6.1f}  {z[1]:3.0f}   {np.mean(Q[:,i,0]>Q[:,0,0])*100:3.0f}% |            {f.mean()*100:+.2f}   {np.mean(f>0)*100:3.0f}   {d:+.2f} ({t:+.1f})   {np.nanmean(x[:,3]):.1f}")
print('\none single extra look, by the hour (every signal, vs now):'); 
for sd in ('both','profit','loss'): print(f'  {sd:7s}',' | '.join(f"{9+k if k<4 else k-3}:00 {paired(sg(P,var((k,),sd),a,b)[:,2],base[:,2],base[:,0])[0]:+.2f} ({paired(sg(P,var((k,),sd),a,b)[:,2],base[:,2],base[:,0])[1]:+.1f})" for k in range(1,7)))
