"""Every exit plan a broker could hold for us, tuned on 2009-2017 only and then judged on 2018-2026."""
from ex_core import *
import itertools
A=lambda **k:k; V=[('now',A())]
for tp in (.04,.05,.06,.08,.10,.12): V.append((f'profit +{tp*100:.0f}% rests at broker',A(tpr=tp,tpc=INF)))
for sl in (.06,.08,.10,.12,.15,.20): V.append((f'stop -{sl*100:.0f}% rests, no closing stop',A(slr=sl,slc=INF)))
for sl in (.12,.15,.20,.25): V.append((f'emergency stop -{sl*100:.0f}% rests + rules now',A(slr=sl)))
for tr in (.06,.08,.10,.12,.15): V.append((f'trailing stop {tr*100:.0f}% rests, no closing stop',A(trail=tr,slc=INF)))
for tr in (.06,.08,.10): V.append((f'trailing stop {tr*100:.0f}% rests, no target',A(trail=tr,slc=INF,tpc=INF)))
for tp,sl in itertools.product((.05,.06,.08,.10),(.08,.10,.12,.15)): V.append((f'both rest +{tp*100:.0f}/-{sl*100:.0f}%',A(tpr=tp,slr=sl,tpc=INF,slc=INF)))
for tp,sl in itertools.product((.06,.08),(.15,.20)): V.append((f'+{tp*100:.0f}% rests, -{sl*100:.0f}% emergency, -10% on close',A(tpr=tp,slr=sl,tpc=INF)))
for tc,sc in itertools.product((.04,.06,.08,INF),(.07,.10,.13,INF)):
    if (tc,sc)!=(.06,.10): V.append((f'closing rules +{tc*100:.0f}/-{sc*100:.0f}%' if tc<1 and sc<1 else f'closing rules {"no target" if tc>1 else f"+{tc*100:.0f}%"} / {"no stop" if sc>1 else f"-{sc*100:.0f}%"}',A(tpc=tc,slc=sc)))
nm=[v[0] for v in V]; vs=[v[1] for v in V]
R1=reruns(vs,'2009-06-01','2017-12-29',n=80); R2=reruns(vs,'2018-01-02','2026-12-21',n=80)
o=np.argsort(-R1[:,:,0].mean(0)); print(f"{len(V)} exit plans. Sorted by 2009-2017 (the tuning years); right side = later years, never used to choose"); print(f"{'':44s} 2009-17: %/yr win% <-12%/yr drop | 2018-26: %/yr win% <-12%/yr drop  beats now in")
for k in list(o[:14])+[i for i in o[14:] if i==0]+list(o[-4:]):
    a,b=R1[:,k].mean(0),R2[:,k].mean(0); print(f"{nm[k]:44s} {a[0]:+14.1f} {a[1]:4.0f} {a[7]:8.1f} {a[5]:+4.0f} | {b[0]:+14.1f} {b[1]:4.0f} {b[7]:8.1f} {b[5]:+4.0f}  {np.mean(R2[:,k,0]>R2[:,0,0])*100:3.0f}%")
print('rank of the current rules: 2009-17',int(np.where(o==0)[0][0])+1,' 2018-26',int(np.where(np.argsort(-R2[:,:,0].mean(0))==0)[0][0])+1,'of',len(V)); print('do the tuning years predict the later years? correlation of plans %.2f'%np.corrcoef(R1[:,:,0].mean(0),R2[:,:,0].mean(0))[0,1])
print('\nmost wins in 2009-17:'); o=np.argsort(-R1[:,:,1].mean(0))
for k in o[:6]:
    a,b=R1[:,k].mean(0),R2[:,k].mean(0); print(f"{nm[k]:44s} {a[0]:+14.1f} {a[1]:4.0f} {a[7]:8.1f} {a[5]:+4.0f} | {b[0]:+14.1f} {b[1]:4.0f} {b[7]:8.1f} {b[5]:+4.0f}  {np.mean(R2[:,k,0]>R2[:,0,0])*100:3.0f}%")
