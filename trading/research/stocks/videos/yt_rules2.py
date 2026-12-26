"""The remaining rule cards (indicator tests, weekly and swing videos). Stops and targets are judged on the close and sold the next morning, the way the bot works, as the cards say."""
from yt_core import *
from yt_ind import _sma,_ema,_rma,_hi,_lo,_lag,_atr,_tr
c,o,h,l=C,O,H,L; e=lambda n:I('ema',n); s_=lambda n:I('sma',n); A14=I('atr',14); up200=c>e(200); lo10=I('ll',10); lo5=I('ll',5); ab=c>s_(200); pc=lg(c); rng=np.maximum(h-l,1e-9)
mac,mas=I('macd'),I('macds'); R14=I('rsi',14); bm,bs=I('bbm',20),I('bbs',20); vr50=V/np.maximum(lg(I('vsma',50)),1); vr20=V/np.maximum(I('vsma',20),1); spy=c[:,[0]]
F={}
def add(nm,**k): k.setdefault('order',False); F[nm]=k
mx=xup(mac,mas)&(mac<0); adx=I('adxx',14)
add('IND01 MACD cross under zero, 200 EMA, 1.5R',ent=mx&up200,stop=lo10,rr=1.5,mh=250)
add('IND02 same, stop at the 200 EMA (the "86%" video)',ent=mx&(mas<0)&up200,stop=e(200),rr=1.5,mh=250)
add('IND03 MACD repaired: ADX 25, a day\'s range over the 200',ent=mx&up200&(adx>=25)&(c-e(200)>=A14),stop=e(200),rr=1.5,mh=250)
add('IND04 the "87%" video: goal half the risk, stop at the 200',ent=mx&up200,stop=e(200),rr=.5,mh=250)
tri=(I('st',10,1.)>0).astype(int)+(I('st',11,2.)>0)+(I('st',12,3.)>0); flip=new(I('st',10,1.)>0)|new(I('st',11,2.)>0)|new(I('st',12,3.)>0)
add('IND08 triple Supertrend turns up on 1.5x volume',ent=(tri>=2)&flip&(vr20>1.5)&up200,stop=np.where(I('st',12,3.)>0,I('stl',12,3.),nan),rr=1.5,mh=250)
hh20,ll20=lg(I('hh',20)),lg(I('ll',20))
@njit(cache=True)
def _first(C,H,L,hh,ll):
    T,S=C.shape; r=np.zeros((T,S),np.bool_)
    for s in range(S):
        low=False
        for t in range(T):
            if np.isnan(C[t,s]) or np.isnan(hh[t,s]): continue
            if L[t,s]<ll[t,s]: low=True
            elif H[t,s]>hh[t,s]:
                if low: r[t,s]=True
                low=False
    return r
f20=_first(C,H,L,hh20,ll20); add('IND09 Donchian: first 20-day high after a 20-day low',ent=f20,stop=I('ll',20),rr=1.5,mh=250); add('IND09b same, above the 200 EMA',ent=f20&up200,stop=I('ll',20),rr=1.5,mh=250)
ku=e(20)+2*I('atr',10); fb=(np.minimum(o,c)>ku); add('IND10 Keltner: whole candle over the band',ent=new(fb)&up200,stop=lo10,rr=1.5,mh=250)
hi20=per(lambda o,h,l,c,v:_sma(h,20)); add('IND11 whole candle over the 20-day average of highs',ent=new(l>hi20)&up200,stop=lo10,rr=1.5,mh=250)
def _stc(o,h,l,c,v):
    x=_ema(c,23)-_ema(c,50)
    def st(x):
        a,b=_lo(x,10),_hi(x,10); k=np.where(b>a,100*(x-a)/np.where(b>a,b-a,1),0.); k=np.nan_to_num(k); r=np.empty(len(k)); r[0]=k[0]
        for i in range(1,len(k)): r[i]=r[i-1]+.5*(k[i]-r[i-1])
        return r
    return st(st(x))
stc=per(_stc,first=80); add('IND14 Schaff Trend Cycle over 25',ent=xup(stc,25)&up200,stop=lo10,rr=1.5,mh=250)
ar=per(lambda o,h,l,c,v:_aroon(h,l,14),2) if False else None
@njit(cache=True)
def _aroon(h,l,n):
    u=np.full(len(h),np.nan); d=np.full(len(h),np.nan)
    for i in range(n,len(h)): u[i]=100*h[i-n:i+1].argmax()/n; d[i]=100*l[i-n:i+1].argmin()/n
    return u,d
au,ad=per(lambda o,h,l,c,v:_aroon(h,l,14),2); add('IND16 Aroon 100 / 0, stop at the SAR',ent=new((au>=100)&(ad<=0))&up200&(I('psl')<c),stop=I('psl'),rr=1.5,mh=250)
add('IND17 close over the upper Bollinger band',ent=xup(c,bm+2*bs)&up200,stop=bm,rr=1.5,mh=250)
osb=(c<bm-2*bs)&(R14<30); add('IND18 back inside the lower band after RSI under 30',ent=within(osb,4)&(c>bm-2*bs)&(lg((c<=bm-2*bs))==1),stop=lo5,rr=1.5,mh=250)
add('IND20 Williams %R(2) under -90, sell over yesterday\'s high',ent=(I('wpr',2)<-90)&ab,ex=(c>lg(h))|(I('wpr',2)>-30),mh=10)
add('IND22 CCI(9) under -90, sell over yesterday\'s high',ent=(I('cci',9)<-90)&ab,ex=c>lg(h),mh=10)
def _mfi2(o,h,l,c,v): t=(h+l+c)/3; f=t*v; d=np.diff(t,prepend=t[0]); u=_sma(np.where(d>0,f,0),2); w=_sma(np.where(d<0,f,0),2); return 100*u/np.maximum(u+w,1e-9)
mf2=per(_mfi2); add('IND23 Money Flow(2) under 10, sell over 90',ent=(mf2<10)&ab,ex=mf2>90,mh=10)
k6=e(6)-1.3*I('atr',6); add('IND24 Keltner dip: under EMA6 - 1.3 ATR, sell over EMA6',ent=(c<k6)&ab,ex=c>e(6),mh=10); add('IND24b same without the 200-day filter',ent=(c<k6),ex=c>e(6),mh=10)
add('IND25 under the 5-day low, sell over the 5-day high',ent=(c<lg(I('ll',5)))&ab,ex=c>lg(I('hh',5)),mh=10)
mdn=xdn(mac,mas); add('IND26 MACD cross with RSI under 30 in 5 days, no stop',ent=xup(mac,mas)&within(R14<30,5),ex=mdn&within(R14>70,5),mh=1000)
add('IND27 MACD cross with Money Flow under 25, no stop',ent=xup(mac,mas)&within(m['mfi']<25,5),ex=mdn&within(m['mfi']>70,5),mh=1000)
k14=I('stk',14,3,3); add('IND28 stochastic under 20, then a MACD cross, 1.5R',ent=xup(mac,mas)&within(k14<20,10)&up200,stop=lo10,rr=1.5,mh=250)
def _smma(x,n): return _rma(x,n)
jaw,teeth,lips=per(lambda o,h,l,c,v:(_lag(_smma((h+l)/2,13),8),_lag(_smma((h+l)/2,8),5),_lag(_smma((h+l)/2,5),3)),3,first=40)
add('IND30 SAR flip with the Alligator, 1.5R',ent=new(I('ps')>0)&up200&(c>jaw)&(lips>teeth)&(teeth>jaw),stop=I('psl'),rr=1.5,mh=250)
mend=np.append(MON[1:]!=MON[:-1],False)[:,None]&np.ones((T,S),bool)
rej=(l<ll20)&(c>ll20)&(c>o); add('IND38 rejection of a 20-day low, goal half the risk ("76%")',ent=rej,stop=l,rr=.5,mh=60)
roc=c/lg(c,9)-1; add('IND39 9-day rate of change crosses zero',ent=xup(roc,0)&ab,ex=xdn(roc,0),mh=250)
# weeks and months
import datetime as DT
wk=np.array([DT.date.fromisoformat(str(d)[:10]).isocalendar()[0]*100+DT.date.fromisoformat(str(d)[:10]).isocalendar()[1] for d in dates]); st_=np.r_[0,np.where(wk[1:]!=wk[:-1])[0]+1]; wl=np.r_[st_[1:]-1,T-1]; nW=len(wl)
WC=C[wl].copy(); WH=np.fmax.reduceat(H,st_,0); WL=np.fmin.reduceat(L,st_,0); WV=np.add.reduceat(np.nan_to_num(V),st_,0); wend=np.zeros(T,bool); wend[wl[:-1]]=True; wend=wend[:,None]&np.ones((T,S),bool)
def wr(X,n,f,shift=1):
    """f over the n weeks before (shift 1) or up to and including (shift 0) each week"""
    r=np.full(X.shape,nan); w=np.lib.stride_tricks.sliding_window_view(X,n,axis=0); y=f(w,axis=-1); r[n-1+shift:]=y[:len(y)-shift] if shift else y; return r
def wema(X,n):
    r=np.full(X.shape,nan); a=2/(n+1); x=np.full(X.shape[1],nan)
    for i in range(len(X)): x=np.where(np.isnan(x),X[i],np.where(np.isnan(X[i]),x,a*X[i]+(1-a)*x)); r[i]=x
    return r
def dn(Xw,fill=nan):
    r=np.full((T,Xw.shape[1]),fill,dtype=float if fill!=False else bool) if fill is not False else np.zeros((T,Xw.shape[1]),bool); r[wl]=Xw; return r
def ff(x):
    r=np.array(x,float); 
    for i in range(1,len(r)): r[i]=np.where(np.isnan(r[i]),r[i-1],r[i])
    return r
wlag=lambda X,n:np.vstack([np.full((n,X.shape[1]),nan),X[:-n]]); wg=lambda n:WC/wlag(WC,n)-1
mk100=(WC[:,[0]]>wr(WC[:,[0]],100,np.mean,0)); on100=dn(np.repeat(mk100,S,1),False); off100=wend&~on100
hiC50=wr(WC,50,np.max); add('SW02 weekly 50-week high, 20% trailing stop',ent=on100&dn(WC>hiC50,False),rank=dn(wg(50)),trp=.20,mh=5000)
gapy=within(abs(o/pc-1)>.05,1); g60=per(lambda o,h,l,c,v:_hi((abs(o/np.r_[o[0],c[:-1]]-1)>.05).astype(float),60)); add('SW03 weekly 40-week high, no gaps, 30% trailing stop',ent=on100&dn(WC>wr(WC,40,np.max),False)&(g60==0),ex=off100,rank=dn(wg(50)),trp=.30,mh=5000)
add('SW04 weekly leaders by 80-week gain, sell at a 25-week low',ent=on100&dn(WC>hiC50,False),ex=off100|dn(WC<wr(WL,25,np.min),False),rank=dn(wg(80)),mh=5000)
hiH50=wr(WH,50,np.max); add('SW05 Donchian weekly: 50-week high in, 40-week low out',ent=wend&dn(WC>hiH50,False),ex=dn(WC<wr(WL,40,np.min),False),rank=dn(wg(50)),mh=5000)
add('SW05b same, 4-week low out',ent=wend&dn(WC>hiH50,False),ex=dn(WC<wr(WL,4,np.min),False),rank=dn(wg(50)),mh=5000)
spyup=(spy>s_(200)[:,[0]])&np.ones((T,S),bool); hh55,ll10,ll20x=lg(I('hh',55)),lg(I('ll',10)),ll20; N20=I('atr',20)
add('SW06 Turtles 55/20 with a market filter, stop 2 ATR',ent=new(c>hh55)&spyup,ex=c<ll20x,stop=c-2*N20,rank=c/lg(c,55),mh=5000)
s10,s20,s50,s150,s200=s_(10),s_(20),s_(50),s_(150),s_(200); hi63=I('hh',63); 
@njit(cache=True)
def _runup(h,l,n):
    r=np.full(len(h),np.nan)
    for i in range(n-1,len(h)):
        lo=max(l[i-n+1],1e-9); b=1.0
        for j in range(i-n+2,i+1): b=max(b,h[j]/lo); lo=max(min(lo,l[j]),1e-9)
        r[i]=b
    return r
ru63=per(lambda o,h,l,c,v:_runup(h,l,63)); base10=lg(I('hh',10))/lg(I('ll',10))-1
add('SW07 Qullamaggie: 30% run, tight base, breakout on volume',ent=spyup&(ru63>=1.3)&(base10<=.10)&(s10>s20)&(s20>s50)&(s10>lg(s10,5))&(s20>lg(s20,5))&(s50>lg(s50,5))&(c>hh20)&(vr50>=1.4)&(c-l<=N20),stop=l,ex=c<s10,rank=c/lg(c,63),mh=200)
g126=c/lg(c,126)-1
for g_ in (.10,.05): add(f'SW08 episodic pivot: gap {g_*100:g}%+ on 3x volume, 20-day trail',ent=(o>=(1+g_)*pc)&(c>=o)&(vr50>=3)&(lg(g126)<=.30)&(c-l<=1.5*N20),stop=l,ex=c<s20,rank=vr50,mh=60)
hc252,lc252=I('hc',252),I('lc',252); swk=dn(np.repeat(WC[:,[0]]>wema(WC[:,[0]],40),S,1).astype(float)); spy40=ff(swk)==1; hh15,ll15=lg(I('hh',15)),lg(I('ll',15)); rngp=(h-l)/c; ar15=per(lambda o,h,l,c,v:_sma((h-l)/c,15)); ar50=per(lambda o,h,l,c,v:_sma((h-l)/c,50))
add('SW09 Minervini: trend template + tight 3-week base',ent=spy40&(c>s50)&(s50>s150)&(s150>s200)&(s200>lg(s200,21))&(c>=1.3*lc252)&(c>=.75*hc252)&(g126>g126[:,[0]])&((hh15-ll15)/hh15<=.10)&(lg(ar15)<.75*lg(ar50,16))&(lg(I('vsma',15))<lg(I('vsma',50)))&(c>hh15)&(vr50>=1.4),trp=.08,ex=c<s50,rank=g126,mh=500)
rs=2*(c/lg(c,63)-1)+(lg(c,63)/lg(c,126)-1)+(lg(c,126)/lg(c,189)-1)+(lg(c,189)/lg(c,252)-1); rsp=pct(np.where(E,rs,nan),E); hh25,ll25=lg(I('hh',25)),lg(I('ll',25)); dep=1-ll25/hh25; pre=lg(I('ll',126),26)
add('SW10 O\'Neil flat base, +20% / -8%',ent=spyup&(dep>=.03)&(dep<=.15)&(hh25>=1.3*pre)&(c>hh25+.10)&(c<=1.05*(hh25+.10))&(vr50>=1.4)&(c>=.85*I('hh',252))&(rsp>=.8),sl=.08,tp=.20,rank=rs,mh=126)
w30=wr(WC,30,np.mean,0); ratio=WC/WC[:,[0]]; mans=ratio/wr(ratio,52,np.mean,0)-1
add('SW12 Weinstein stage 2, sell under the 30-week average',ent=wend&dn((WC>w30)&(w30>wlag(w30,4))&(WC>wr(WH,26,np.max))&(WV>=2*wr(WV,10,np.mean))&(mans>0)&(WC[:,[0]]>w30[:,[0]]),False),ex=dn(WC<w30,False),rank=dn(mans),mh=5000)
add('SW12b same without the breakout and volume tests',ent=wend&dn((WC>w30)&(w30>wlag(w30,4))&(mans>0)&(WC[:,[0]]>w30[:,[0]]),False),ex=dn(WC<w30,False),rank=dn(mans),mh=5000)
bt,bb=wr(WH,6,np.max),wr(WL,6,np.min); wst=bb+(bt-bb)/3; e20w=wema(WC,20)
add('SW13 Darvas weekly boxes, 20-week average out',ent=wend&dn(((bt-bb)/bt<=.20)&(WC>=1.04*bt)&((WC-WL)/np.maximum(WH-WL,1e-9)>=.75)&(WC>e20w)&(wema(WC,10)[:,[0]]>e20w[:,[0]])&(WV>wr(WV,10,np.mean))&((WC-wst)/WC<=.16),False),stop=dn(wst),ex=dn(WC<e20w,False),rank=dn(wg(26)),mh=5000)
q4=(c>=1.04*pc); add('SW14 Stockbee: 4% day after a quiet base, +8% or 5 days',ent=q4&(V>lg(V))&((c-l)/rng>=.7)&(base10<=.10)&spyup,stop=l,tp=.08,rank=s_(7)/s_(65),mh=5)
ath=per(lambda o,h,l,c,v:np.maximum.accumulate(c),first=1260)
for k_ in (5,10): add(f'SW15 all-time high, {k_} ATR trailing stop',ent=(c>=ath),rank=c/lg(c,252),tra=float(k_),atr=I('atr',42),mh=5000)
e21=e(21); add('SW17 pullback to the 21 EMA, 1:2',ent=spyup&(e21>s50)&(s50>s200)&(e21>lg(e21,5))&within(c>=1.04*e21,10)&(l<=1.01*e21)&(c>e21)&(c>o),stop=np.minimum(l,lg(l)),rr=2,ex=c<s50,rank=c/lg(c,63),mh=250)
add('SW18 pullback to the 50-day, 1:2',ent=spyup&(s50>s150)&(s150>s200)&(s50>lg(s50,20))&(I('hc',20)>=1.05*s50)&(l<=1.01*s50)&(c>=s50)&(c>o),stop=I('ll',3),rr=2,rank=g126,mh=40)
r10=I('rsi',10); add('SW19 RSI(10) under 30, market over its 200-day, lowest first',ent=(r10<30)&ab&spyup,ex=r10>40,rank=-r10,mh=10)
# monthly
mc=[i for i in range(T-1) if MON[i]!=MON[i+1]]; mon_on=np.zeros(T,bool)
for q_,i in enumerate(mc):
    if q_>=9: mon_on[i]=C[i,0]>np.mean([C[j,0] for j in mc[q_-9:q_+1]])
g200=c/lg(c,200)-1; rk200=(-np.where(E&np.isfinite(g200),g200,-9)).argsort(1).argsort(1); mon=np.zeros(T,bool); mon[mc]=True; mon=mon[:,None]&np.ones((T,S),bool); mo_=mon_on[:,None]&np.ones((T,S),bool)
add('SW01 monthly: top 3 by 40-week gain, market over 10 months',ent=mo_&(rk200<12),ex=mon&(~mo_|(rk200>=9)),rank=g200,mh=5000)
mm=m['mom12']; rkm=(-np.where(E&np.isfinite(mm),mm,-9)).argsort(1).argsort(1); spyr=(spy/lg(c,252)[:,[0]]-1>.02)
add('SW21 dual momentum: top 3 while SPY beats cash',ent=mon&spyr&(rkm<12),ex=mon&(~spyr|(rkm>=9)),rank=mm,mh=5000)
def _clen(o,h,l,c,v):
    y=np.log(c); n=90; r=np.full(len(c),np.nan); x=np.arange(n)-(n-1)/2; w=np.lib.stride_tricks.sliding_window_view(y,n); b=(w*x).sum(1)/(x*x).sum(); v_=((w-w.mean(1,keepdims=True))**2).sum(1); r[n-1:]=(np.exp(250*b)-1)*np.where(v_>0,b*b*(x*x).sum()/np.where(v_>0,v_,1),0); return r
cl=per(_clen); mxg=per(lambda o,h,l,c,v:_hi(np.r_[0,abs(c[1:]/c[:-1]-1)],90)); elig=(c>s_(100))&(mxg<=.15); clp=pct(np.where(E,cl,nan),E)
add('SW22 Clenow: smoothest trends, weekly',ent=wend&elig&spyup,ex=wend&(~elig|~(clp>=.8)),rank=cl,mh=5000)
mk10=np.repeat(WC[:,[0]]>wr(WC[:,[0]],10,np.mean,0),S,1); add('SW23 weekend trend trader: 20-week high, 40% trail',ent=dn(mk10&(WC>wr(WH,20,np.max))&(wg(20)>.30),False),trp=.40,rank=dn(wg(20)),mh=5000)
add('SW24 Oliver Kell: base and break on the 10/20 EMA',ent=spyup&(e(10)>e(20))&(e(20)>s50)&((lg(I('hh',10))-lg(I('ll',10)))/lg(I('hh',10))<=.08)&(lg(I('ll',10))>=.97*e(20))&(c>lg(I('hh',10)))&(c/lg(c,20)>(c/lg(c,20))[:,[0]]),stop=lg(I('ll',10)),ex=c<e(20),rank=c/lg(c,63),mh=250)
tom=np.zeros(T,bool); left=np.array([np.sum(MON[i+1:i+6]==MON[i]) for i in range(T)]); done=np.array([np.sum(MON[max(0,i-5):i+1]==MON[i]) for i in range(T)]); tom_in=(left==3)[:,None]&np.ones((T,S),bool); tom_out=(done==3)[:,None]&np.ones((T,S),bool)
add('SW25 turn of the month in the top 3 by 40-week gain',ent=tom_in,ex=tom_out,rank=g200,mh=12)
e5w=wema(WC,5); armed=ff(dn((e5w>e20w).astype(float)))==1; e20d=ff(dn(e20w)); add('SW26 weekly rotation: 5/20-week EMA leaders',ent=wend&armed&(c>e20d)&spy40&(c>=.85*hc252)&(g126>g126[:,[0]]),ex=(c<e20d)|(wend&~armed),rank=g126,mh=5000)
add('SW27 200-day high, 6 ATR trailing stop',ent=new(c>lg(I('hc',200)))&spyup,tra=6.,atr=N20,rank=g200,mh=5000)
if __name__=='__main__':
    import sys; ks=list(F); a,b=int(sys.argv[2]),int(sys.argv[3]); R=[(k,F[k]) for k in ks[a:b]]
    if sys.argv[1]=='table': print(len(ks),'rules'); table(R)
    else: accts([('LIVE RULE',LIVE_D)],n=12,rank=SC); accts(R,n=12,head=False,size=np.ones((T,S)) if sys.argv[1]=='alone1' else SZ)
