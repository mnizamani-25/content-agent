"""Day trading rules from the videos on real 5-minute prices: 59 of the most-traded stocks plus SPY, 2026-02-23 to 2026-12-24 (all Robinhood has).
A signal is judged when a 5-minute bar closes, bought at the next bar's open, always flat by the closing bell. One trade per stock per day, long only."""
import sys,numpy as np
from numba import njit
Z=np.load('/tmp/claude-0/s/472803025735/scratchpad/yt/m5/m5.npz'); A=Z['A'].astype(float); syms=[str(s) for s in Z['syms']]; days=[str(d) for d in Z['days']]; ND,NS,NB=A.shape[:3]
o,h,l,c,v=(A[...,i] for i in range(5)); lastb=(~np.isnan(c)).sum(2)-1
def dayv(f): return f
cv=np.nancumsum(v,2); vw=np.nancumsum((h+l+c)/3*np.nan_to_num(v),2)/np.maximum(cv,1); hod=np.maximum.accumulate(np.nan_to_num(h,nan=-1),2); lod=np.minimum.accumulate(np.nan_to_num(l,nan=1e18),2)
do=o[:,:,0]; dh=np.nanmax(h,2); dl=np.nanmin(l,2); dc=np.take_along_axis(c,np.maximum(lastb,0)[...,None],2)[...,0]
def prev(x,n=1): r=np.full(x.shape,np.nan); r[n:]=x[:-n]; return r
pdc,pdh,pdl=prev(dc),prev(dh),prev(dl); gap=do/pdc-1
tr=np.maximum(dh-dl,np.maximum(abs(dh-prev(dc)),abs(dl-prev(dc)))); datr=np.full((ND,NS),np.nan)
for i in range(15,ND): datr[i]=np.nanmean(tr[i-14:i],0)
fv=np.nansum(v[:,:,:1],2); rv=np.full((ND,NS),np.nan)
for i in range(14,ND): rv[i]=fv[i]/np.nanmean(fv[i-14:i],0)
@njit(cache=True)
def emas(c,n):
    D,S,B=c.shape; r=np.full(c.shape,np.nan); a=2/(n+1)
    for s in range(S):
        x=np.nan
        for d in range(D):
            for k in range(B):
                if np.isnan(c[d,s,k]): continue
                x=c[d,s,k] if np.isnan(x) else a*c[d,s,k]+(1-a)*x; r[d,s,k]=x
    return r
e9,e20,e50,e200=(emas(c,n) for n in (9,20,50,200)); w3=lambda x:x[...,None]
K=np.arange(NB)[None,None,:]
def pb(x,n=1): r=np.full(x.shape,np.nan); r[...,n:]=x[...,:-n]; return r      # n bars earlier the same day
def orh(n): return np.nanmax(h[:,:,:n],2)
def orl(n): return np.nanmin(l[:,:,:n],2)
@njit(cache=True)
def play(o,h,l,c,sig,stop,rr,tgt,ex,first,lastk,lastb,slip):
    """first..lastk: bars in which a signal counts. Stop before target when one bar touches both. Rows: day, stock, entry bar, gross result, net result, exit bar, why, risk"""
    D,S,B=c.shape; out=np.empty((D*S,8)); n=0
    for d in range(D):
        for s in range(S):
            e=lastb[d,s]
            for k in range(first,min(lastk,e-1)+1):
                if not sig[d,s,k] or np.isnan(o[d,s,k+1]): continue
                p=o[d,s,k+1]; lo=stop[d,s,k]
                if not np.isnan(lo) and lo>=p: continue
                up=tgt[d,s,k] if not np.isnan(tgt[d,s,k]) else (p+rr*(p-lo) if (not np.isnan(rr) and not np.isnan(lo)) else 1e18)
                if up<=p: continue
                q=np.nan; w=0; j=k+1
                while j<=e:
                    if not np.isnan(lo) and l[d,s,j]<=lo: q=min(lo,o[d,s,j]); w=2; break
                    if h[d,s,j]>=up: q=max(up,o[d,s,j]) if j>k+1 else up; w=1; break
                    if j==e: q=c[d,s,j]; w=4; break
                    if ex[d,s,j]: j+=1; q=o[d,s,j]; w=3; break
                    j+=1
                if np.isnan(q): break
                out[n]=np.array([d,s,k+1,q/p-1,q*(1-(0 if w==1 else slip))/(p*(1+slip))-1,j,w,(p-lo)/p if not np.isnan(lo) else np.nan]); n+=1; break
    return out[:n]
NX=np.zeros(c.shape,bool); NT=np.full(c.shape,np.nan); full=lambda x:np.broadcast_to(x,c.shape).astype(float).copy()
def P(sig,stop=NT,rr=np.nan,tgt=NT,ex=NX,first=0,lastk=70,slip=.0005,skipspy=True):
    s=np.asarray(sig)&~np.isnan(c)
    if skipspy: s=s.copy(); s[:,0]=False
    return play(o,h,l,c,s,full(stop),float(rr),full(tgt),np.asarray(ex)&np.ones(c.shape,bool),first,lastk,lastb,slip)
rk=np.nan_to_num(rv,nan=0)
def account(R,rank=None,maxn=3):
    """a third of the account in each of the first three signals of the day (busiest opening first when several come at once); sale money is usable the next day"""
    rank=rk if rank is None else rank; eq=np.ones(ND)
    for d in range(ND):
        x=R[R[:,0]==d]
        if len(x): i=np.lexsort((-rank[d,x[:,1].astype(int)],x[:,2]))[:maxn]; eq[d]=1+x[i,4].sum()/maxn
    return np.cumprod(eq),eq
MID=15+(ND-15)//2
def line(nm,R,rank=None):
    if len(R)<30: print(f'{nm:58s}| only {len(R)} trades'); return
    s=f'{nm:58s}|'
    for lo,hi in ((15,MID),(MID,ND)):
        x=R[(R[:,0]>=lo)&(R[:,0]<hi)]; g=x[:,3]*1e4; _,q=np.unique(x[:,0],return_inverse=True); se=np.sqrt((np.bincount(q,g-g.mean())**2).sum())/len(g); s+=f"{len(x):6d} {np.mean(x[:,4]>0)*100:4.0f} {g.mean():+6.1f} {g.mean()/se:+5.1f} {x[:,4].mean()*1e4:+6.1f} |"
    e,r=account(R[R[:,0]>=15],rank); e=e[14:]/e[14]; dd=(e/np.maximum.accumulate(e)-1).min()*100; s+=f" {(e[-1]-1)*100:+7.1f}% {dd:5.0f}% {np.mean(R[:,5]-R[:,2]+1)*5/60:5.1f}h"; print(s,flush=True)
def head(): print(f"{'':58s}| {days[15]} to {days[MID-1]}          | {days[MID]} to {days[-1]}          |\n{'':58s}|trades  win  bps    t    net  |trades  win  bps    t    net  | account  drop   held")
if __name__=='__main__':
    print(f"{ND} days, {NS-1} stocks. Buy the open, sell the close: average stock {np.nanmean((dc/do-1)[15:,1:])*1e4:+.1f} bps a day, SPY {np.nanmean((dc/do-1)[15:,0])*1e4:+.1f}; overnight: stocks {np.nanmean(gap[15:,1:])*1e4:+.1f}, SPY {np.nanmean(gap[15:,0])*1e4:+.1f}")
    head(); T0=np.ones(c.shape,bool)
    for n in (1,3,6,12):
        H_,L_=w3(orh(n)),w3(orl(n)); sig=(c>H_)&(K>=n); nm=f'{n*5}-minute opening range breakout'
        line(nm+', stop at range low, sell at close',P(sig,stop=L_,first=n)); line(nm+', goal 2x risk',P(sig,stop=L_,rr=2,first=n))
    hot=w3(rv>1.5)&w3(c[:,:,0]>o[:,:,0]); line('5-min breakout, busy open (1.5x) and green first bar',P((c>w3(orh(1)))&hot&(K>=1),stop=w3(orl(1)),first=1))
    line('same, stop 10% of the daily range (the "stocks in play" study)',P((c>w3(orh(1)))&hot&(K>=1),stop=c-.1*w3(datr),first=1,lastk=20))
    above=c>vw; line('VWAP reclaim, stop at day low, sell on close under VWAP',P(above&(pb(c)<pb(vw))&(K>=6),stop=lod,ex=c<vw,first=6,lastk=60))
    line('VWAP reclaim, stop at day low, goal 2x risk',P(above&(pb(c)<pb(vw))&(K>=6),stop=lod,rr=2,first=6,lastk=60))
    bounce=(l<=vw)&above&(c>o)&(pb(vw,6)<vw)&(c>w3(do)); line('VWAP bounce in a rising day, stop under the bar, goal 2x',P(bounce&(K>=6),stop=l-.0005*c,rr=2,first=6,lastk=60)); line('VWAP bounce in a rising day, sell at close',P(bounce&(K>=6),stop=l-.0005*c,first=6,lastk=60))
    g2=w3(gap>.02); line('gap up 2%+ and go: over the first bar, goal 2x risk',P((c>w3(orh(1)))&g2&(K>=1),stop=w3(orl(1)),rr=2,first=1,lastk=18)); line('gap up 2%+ and go: over the first bar, sell at close',P((c>w3(orh(1)))&g2&(K>=1),stop=w3(orl(1)),first=1,lastk=18))
    gd=w3(gap<-.01); line('gap down 1%+, first green bar, goal: fill the gap',P(gd&(c>o)&(K>=1),stop=lod,tgt=w3(pdc),first=1,lastk=18))
    line('red to green: crosses yesterday\'s close from below',P(w3(gap<0)&(c>w3(pdc))&(pb(c)<=w3(pdc))&(K>=1),stop=lod,first=1,lastk=60))
    x920=(e9>e20)&(pb(e9)<=pb(e20))&above; line('9 EMA over 20 EMA above VWAP, sell under the 20 EMA',P(x920&(K>=3),stop=NT,ex=c<e20,first=3,lastk=60)); line('9 EMA over 20 EMA above VWAP, goal 2x, stop day low',P(x920&(K>=3),stop=lod,rr=2,first=3,lastk=60))
    red=c<o; flag=(pb(red.astype(float),1)==1)&(pb(red.astype(float),2)==1)&(c>pb(h))&(pb(hod,3)>w3(do)+.5*w3(datr))&(pb(l)>pb(e20))&above; line('bull flag: strong start, 2 red bars, first new high, goal 2x',P(flag&(K>=5),stop=pb(np.fmin(l,pb(l))),rr=2,first=5,lastk=50))
    line('break of yesterday\'s high, stop VWAP, sell at close',P((c>w3(pdh))&(pb(c)<=w3(pdh))&(K>=1),stop=vw,first=1,lastk=60))
    swp=(w3(np.arange(ND)[:,None]*0+1)>0)&(lod<w3(pdl))&(c>w3(pdl))&(pb(c)<=w3(pdl)); line('sweep of yesterday\'s low and back above, goal 2x',P(swp&(K>=1),stop=lod,rr=2,first=1,lastk=60)); line('sweep of yesterday\'s low and back above, sell at close',P(swp&(K>=1),stop=lod,first=1,lastk=60))
    fvg=(l>pb(h,2))&(pb(c-o)>0); line('fair value gap 10-11 am after a sweep of the low',P(fvg&(pb(lod,1)<w3(pdl))&(K>=6)&(K<18),stop=lod,rr=2,first=6,lastk=17))
    up1=w3(c[:,:,5]/pdc-1); line('up over 1% after 30 min: buy the last half hour',P((K==71)&(up1>.01),first=71,lastk=71)); line('up over 2% on the day at 3 pm: buy the last hour',P((K==65)&(c/w3(pdc)-1>.02),first=65,lastk=65))
    line('new day high after noon, stop VWAP, sell at close',P((c>=hod)&(pb(c)<pb(hod))&(K>=30),stop=vw,first=30,lastk=66)); line('any stock, buy 9:35, sell at close (nothing chosen)',P(T0&(K==0),first=0,lastk=0))
