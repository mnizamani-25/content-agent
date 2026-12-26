"""The videos' ideas as one single change to the live bot: exits, extra filters, another ranking, another dip signal. python3 yt_bot.py exits|filters|filters2|rank|dips [reruns]"""
from yt_core import *
from yt_ind import _sma,_hi,_lo,_atr
from dt import rsi as strat_rsi
import strat,sys
_atr2=lambda h,l,c:_atr(h,l,c,14)
c,o,h,l=C,O,H,L; s_=lambda n:I('sma',n); r2=I('rsi',2); pc=lg(c); rng=h-l; ibs=np.where(rng>0,(c-l)/np.where(rng>0,rng,1),.5); spy=c[:,[0]]; ones=np.ones((T,S),bool)
FR=next(v for k,v in strat._c.items() if k[0]==100)[2]['mix mom1 dip0.5 vol0 macd0.5 fib0'].astype(float); UP=E&(m['mom12']>0)&(m['adx']>20)
assert (np.isnan(SC)==np.isnan(np.where(UP&(m['rsi2']<30),FR,nan))).all()                 # same picks as the live screener
def dip(x,rank=None): return cands(np.where(UP&x,FR if rank is None else rank,nan))
def fil(x): return cands(np.where(x,SC,nan))
def rk(r): return cands(np.where(np.isnan(SC),nan,np.nan_to_num(r,nan=-1e9)))
q=sys.argv[1] if len(sys.argv)>1 else ''; n=int(sys.argv[2]) if len(sys.argv)>2 else 40; L0=[('live rule',{})]
def pctr(x,k): return per2(x,k)
@njit(cache=True)
def _prk(C,X,k):
    """share of the k bars before that are below today's value"""
    T,S=X.shape; r=np.full((T,S),np.nan)
    for s in range(S):
        b=np.empty(k); m_=0
        for t in range(T):
            if np.isnan(C[t,s]) or np.isnan(X[t,s]): continue
            if m_>=k:
                a=0
                for j in range(k): a+=b[j]<X[t,s]
                r[t,s]=a/k
            b[m_%k]=X[t,s]; m_+=1
    return r
@njit(cache=True)
def _streak(c):
    r=np.zeros(len(c))
    for i in range(1,len(c)): r[i]=(r[i-1]+1 if r[i-1]>0 else 1) if c[i]>c[i-1] else (r[i-1]-1 if r[i-1]<0 else -1) if c[i]<c[i-1] else 0
    return r
def fall(x,k): 
    y=x<lg(x)
    r=y.copy()
    for i in range(1,k): r&=lg(y,i)==1
    return r
if q=='exits':
    X=lambda x:dict(exitsig=np.asarray(x,bool)); bench(L0+[('sell over yesterday\'s high (mr_01)',X(c>lg(h))),('sell when RSI2 over 65 (mr_02)',X(r2>65)),('sell when RSI2 over 50',X(r2>50)),('sell after the first up close (mr_03)',X(c>pc)),('sell over the 5-day average (mr_04)',X(c>s_(5))),('sell at a 7-day high close (mr_21)',X(c>=I('hc',7))),
      ('sell over the 10-day average',X(c>s_(10))),('time limit 5 days (mr_05)',dict(maxhold=5)),('time limit 7 days',dict(maxhold=7)),('time limit 10 days',dict(maxhold=10)),('no stop (mr_06)',dict(slc=9.)),('stop -25%',dict(slc=.25)),('stop -15%',dict(slc=.15)),('no profit line (mr_07)',dict(tpc=9.)),
      ('first close above cost (mr_08)',dict(tpc=0.)),('over yesterday\'s high, no profit line, no stop',dict(tpc=9.,slc=9.,**X(c>lg(h)))),('RSI2 over 65, no profit line, no stop',dict(tpc=9.,slc=9.,**X(r2>65))),('over the 5-day average, no line, no stop',dict(tpc=9.,slc=9.,**X(c>s_(5))))],n=n)
VX=lambda:vix()
if q=='filters':
    gapd=o/pc-1<=-.05; gapa=abs(o/pc-1)>=.05; a14=I('atr',14); med=per(lambda o,h,l,c,v:np.r_[np.full(99,np.nan),np.median(np.lib.stride_tricks.sliding_window_view(np.nan_to_num(_atr2(h,l,c)),100),1)] if len(c)>=100 else c*np.nan)
    filt([('its close over its 200-day average (mr_09)',c>s_(200)),('SPY over its 200-day average (mr_10)',(spy>s_(200)[:,[0]])&ones),('no gap down of 5%+ in 10 days (mr_11)',~within(gapd,10)),('no gap of 5%+ either way in 10 days',~within(gapa,10)),('closed in the bottom quarter of the day (mr_12)',ibs<.25),('closed in the bottom tenth',ibs<.10),('closed in the bottom half',ibs<.5),
      ('quiet volume: lowest third of 20 days (mr_13)',_prk(C,V,20)<.33),('calmer than its 100-day usual range (mr_14)',a14<med),('ADX(10) over 30 (mr_15)',I('adxx',10)>30)],n=n)
if q=='filters2':
    r5=I('rsi',5); dn=(c<pc).astype(float); v4=sum(np.nan_to_num(lg(dn,i)) if i else dn for i in range(5))>=4; lhll=(h<lg(h))&(l<lg(l)); L3=lhll&(lg(lhll)==1)&(lg(lhll,2)==1); ll=(l<lg(l)); L3b=ll&(lg(ll)==1)&(lg(ll,2)==1); D3=(I('down')>=3)
    import datetime as DT; wd=np.array([DT.date.fromisoformat(str(d)[:10]).weekday() for d in dates]); Vx,_=vix(); vs=np.array([np.nan if i<9 else Vx[i-9:i+1].mean() for i in range(T)]); left=np.array([np.sum(MON[i+1:i+8]==MON[i]) for i in range(T)]); done=np.array([np.sum(MON[max(0,i-5):i+1]==MON[i]) for i in range(T)])
    filt([('RSI(5) fell three days running (mr_23)',fall(r5,3)),('RSI(2) fell three days running (mr_24)',fall(r2,3)),('4 of the last 5 closes down (mr_28)',v4),('3 days of lower highs and lows (mr_29)',L3),('three lower closes (mr_31)',D3),('three lower lows (mr_33)',L3b),('Monday, closed down (mr_32)',(wd==0)[:,None]&(c<pc)),('not on a Friday',(wd!=4)[:,None]&ones),
      ('VIX 5% over its 10-day average (mr_35)',(Vx>=1.05*vs)[:,None]&ones),('turn of the month only (mr_37)',((left<5)|(done<=2))[:,None]&ones)],n=n)
if q=='rank':
    lr=per(lambda o,h,l,c,v:np.sqrt(np.clip(_sma(np.r_[0,np.diff(np.log(c))]**2,100),0,None))); r=np.random.default_rng(1)
    bench(L0+[('most volatile first, 100 days (mr_16)',dict(cand=rk(lr))),('biggest 5-day loss first (mr_17)',dict(cand=rk(-m['ret5']))),('biggest 100-day gain first (mr_18)',dict(cand=rk(c/lg(c,100)-1))),('quietest volume first (mr_13)',dict(cand=rk(-_prk(C,V,20)))),('lowest RSI2 first',dict(cand=rk(-r2))),('closed lowest in its day first',dict(cand=rk(-ibs))),('closest to its 52-week high first',dict(cand=rk(m['hi52']))),
      ('biggest 12-month gain first',dict(cand=rk(m['mom12']))),('biggest 6-month gain first',dict(cand=rk(m['mom6']))),('calmest first',dict(cand=rk(-lr))),('random order',dict(cand=rk(r.random((T,S))))),('random order, again',dict(cand=rk(r.random((T,S)))))],n=n)
if q=='dips':
    bm,bs=I('bbm',20),I('bbs',20); b5=per(lambda o,h,l,c,v:(lambda q_,sd:(c-(q_-2*sd))/np.maximum(4*sd,1e-9))(_sma(c,5),np.sqrt(np.clip(_sma(c*c,5)-_sma(c,5)**2,1e-12,None)))); st3=lambda x:x&(lg(x)==1)&(lg(x,2)==1)
    crsi=(I('rsi',3)+per(lambda o,h,l,c,v:strat_rsi(_streak(c),2))+100*_prk(C,np.nan_to_num(m['ret1']),100))/3; dvv=per(lambda o,h,l,c,v:_sma(c/((h+l)/2)-1,3)); dv2=_prk(C,np.nan_to_num(dvv),250)
    bench(L0+[('RSI(2) under 10',dict(cand=dip(r2<10))),('RSI(2) under 50',dict(cand=dip(r2<50))),('RSI(10) under 30 (mr_19)',dict(cand=dip(I('rsi',10)<30))),('under the 2.5 Bollinger band (mr_20)',dict(cand=dip(c<bm-2.5*bs))),('under the 2.0 Bollinger band',dict(cand=dip(c<bm-2*bs))),('two-day RSI(2) sum under 35 (mr_22)',dict(cand=dip(r2+lg(r2)<35))),('closed in the bottom fifth (mr_25)',dict(cand=dip(ibs<.2))),
      ('Williams %R(2) under -90 (mr_26)',dict(cand=dip(I('wpr',2)<-90))),('RSI(4) under 25 (mr_27)',dict(cand=dip(I('rsi',4)<25))),('three closes near the lower band (mr_30)',dict(cand=dip(st3(b5<.2)))),('ConnorsRSI under 20 (mr_34)',dict(cand=dip(crsi<20))),('new 10-day low (mr_39)',dict(cand=dip(l<=I('ll',10)))),('DV2 under 0.05 (mr_40)',dict(cand=dip(dv2<.05))),
      ('3% under the 5-day average (mr_41)',dict(cand=dip(c/s_(5)-1<=-.03))),('5% under the 10-day average',dict(cand=dip(c/s_(10)-1<=-.05))),('no dip needed at all',dict(cand=dip(ones))),('RSI2 under 30, no ADX test',dict(cand=cands(np.where(E&(m['mom12']>0)&(m['rsi2']<30),FR,nan)))),('RSI2 under 30, no 12-month test',dict(cand=cands(np.where(E&(m['adx']>20)&(m['rsi2']<30),FR,nan))))],n=n)
