"""The strategy guides in Vibe-Trading as one extra condition on the live bot (guides already covered by the videos, such as candles, smart money and Ichimoku, are not repeated)."""
from yt_core import *
from yt_ind import _sma,_ema
import datetime as DT
ones=np.ones((T,S),bool); dd=[DT.date.fromisoformat(str(d)[:10]) for d in dates]; mo=np.array([x.month for x in dd])[:,None]; wd=np.array([x.weekday() for x in dd])[:,None]
def _hvp(o,h,l,c,v):
    r=np.r_[0,np.diff(np.log(c))]; x=np.sqrt(np.clip(_sma(r*r,20)-_sma(r,20)**2,0,None)); out=np.full(len(c),nan)
    if len(c)>150: w=np.lib.stride_tricks.sliding_window_view(x,120); out[119:]=(w<=w[:,-1:]).mean(1); out[:140]=nan
    return out
hv=per(_hvp); obv=per(lambda o,h,l,c,v:np.cumsum(np.sign(np.r_[0,np.diff(c)])*v)); obm=per(lambda o,h,l,c,v:_sma(np.cumsum(np.sign(np.r_[0,np.diff(c)])*v),20))
up=I('ema',12)>I('ema',26); r14=I('rsi',14)
r=np.where(E,C/lg(C)-1,nan); z=(r-np.nanmean(r,1,keepdims=True))/1.; T0=span('2008-06-02','2008-12-31')[0]; ac=np.full(T,nan)
for t in range(T0,T):                                                            # how much the 100 stocks move together, last 20 days
    k=E[t]; w=C[t-20:t+1][:,k]; w=w[:,np.isfinite(w).all(0)]; q=np.diff(np.log(w),axis=0); q=(q-q.mean(0))/np.where(q.std(0)>0,q.std(0),nan); q=q[:,np.isfinite(q).all(0)]; n_=q.shape[1]; ac[t]=((q.sum(1)**2).mean()-n_)/(n_*(n_-1))
med=np.array([np.nan if t<T0+252 else np.nanmean(ac[t-252:t]<=ac[t]) for t in range(T)])[:,None]
filt([('seasons: only Nov to Mar',np.isin(mo,[11,12,1,2,3])&ones),('seasons: not May to Sep',~np.isin(mo,[5,6,7,8,9])&ones),('weekdays: signal not on a Thursday (Friday buys out)',(wd!=3)&ones),('weekdays: only Thursday signals (Friday buys)',(wd==3)&ones),
 ('quiet stock: volatility in its lowest fifth',hv<.2),('not a wild stock: volatility not in its top fifth',hv<.8),('three votes: EMA 12>26, RSI under 70, OBV rising',up&(r14<70)&(obv>obm)),('EMA 12 over 26',up),('OBV over its average',obv>obm),
 ('market not moving as one block (lower 80%)',(med<.8)&ones),('market moving as one block (top 20%)',(med>=.8)&ones)],n=40)
