"""The videos' strategies as exact daily rules. Each: entry on the close (new signal), exits as taught. Settings in the text."""
from yt_core import *
c,o,h,l=C,O,H,L; e=lambda n:I('ema',n); s_=lambda n:I('sma',n); R14=I('rsi',14); A14=I('atr',14); up200=c>e(200); lo10=I('ll',10); lo5=I('ll',5)
mac,mas=I('macd'),I('macds'); k14,d14=I('stk',14,3,3),I('std',14,3,3); sk,sd_=I('srk',14,14,3,3),I('srd',14,14,3,3)
bm,bs=I('bbm',20),I('bbs',20); bl,bu=bm-2*bs,bm+2*bs; vr=V/np.maximum(I('vsma',20),1); pc=lg(c); rng=np.maximum(h-l,1e-9); body=abs(c-o); red=c<o; green=c>o
F={}      # name -> dict
def add(nm,**k): F[nm]=k
# --- indicator videos
add('MACD cross below zero, above 200 EMA, 1:1.5',ent=xup(mac,mas)&(mac<0)&up200,stop=np.minimum(lo10,e(200)),rr=1.5)
add('RSI over 50 + stochastic from under 20 + MACD, 1:1.5',ent=new((R14>50)&(mac>mas)&within(k14<20,10)&(k14<80)),stop=lo10,rr=1.5)
add('Stoch RSI cross, EMA 8>14>50, stop 3 ATR, goal 2 ATR',ent=xup(sk,sd_)&(e(8)>e(14))&(e(14)>e(50))&(c>e(8)),stop=c-3*A14,rr=2/3)
add('EMA 9 crosses over 21, sell on cross back',ent=xup(e(9),e(21)),ex=e(9)<e(21),mh=250)
add('EMA 9/21 cross above 200 EMA, 1:2',ent=xup(e(9),e(21))&up200,stop=lo10,rr=2)
add('golden cross 50/200, sell on cross back',ent=xup(s_(50),s_(200)),ex=s_(50)<s_(200),mh=2000)
add('Supertrend 10,3 flip above 200 EMA, sell on flip',ent=new(I('st',10,3.)>0)&up200,ex=I('st',10,3.)<0,mh=250)
add('Supertrend 10,3 flip above 200 EMA, 1:1.5',ent=new(I('st',10,3.)>0)&up200,stop=I('stl',10,3.),rr=1.5)
tri=(I('st',10,1.)>0).astype(int)+(I('st',11,2.)>0)+(I('st',12,3.)>0)
add('triple Supertrend (2 of 3) + stoch RSI, above 200 EMA',ent=(tri>=2)&xup(sk,sd_)&(sk<20)&up200,stop=np.where(I('st',11,2.)>0,I('stl',11,2.),I('stl',12,3.)),rr=1.5)
add('Parabolic SAR flip above 200 EMA, 1:1',ent=new(I('ps')>0)&up200,stop=I('psl'),rr=1)
add('SAR flip + MACD up, above 200 EMA, 1:1',ent=new((I('ps')>0)&(mac>mas))&up200,stop=I('psl'),rr=1)
add('Bollinger lower touch + RSI under 30, sell at middle',ent=new((c<bl)&(R14<30)),ex=c>bm,stop=c-3*A14,mh=30)
add('ADX over 25, +DI crosses -DI, 1:1.5',ent=xup(I('pdi',14),I('mdi',14))&(I('adxx',14)>25),stop=lo10,rr=1.5)
cl_top=np.fmax(I('spana'),I('spanb'))
add('Ichimoku: over the cloud, tenkan crosses kijun, 1:1.5',ent=xup(I('tenkan'),I('kijun'))&(c>cl_top),stop=I('kijun')-A14,rr=1.5)
add('Ichimoku cloud breakout, sell under kijun',ent=new(c>cl_top)&(I('tenkan')>I('kijun')),ex=c<I('kijun'),mh=250)
hg=(I('hac')>I('hao')); flat=hg&(abs(I('hal')-np.minimum(I('hao'),I('hac')))<1e-9)
add('Heikin Ashi turns green, no lower wick, above 200 EMA',ent=new(hg)&flat&up200,ex=~hg,mh=60)
add('Heikin Ashi green + stoch RSI cross, above 200 EMA, 1:1.5',ent=flat&within(xup(sk,sd_)&(sk<50),3)&up200&new(flat),stop=lo5,rr=1.5)
add('Vortex cross above 200 EMA, 1:1.5',ent=xup(I('vip',14),I('vim',14))&up200,stop=lo10,rr=1.5)
add('Chandelier Exit flip above 200 EMA, 1:1.5',ent=new(I('chand',22,3.)>0)&up200,stop=lo10,rr=1.5)
add('UT Bot (1, ATR 10) buy, sell on its sell signal',ent=new(I('ut',1.,10)>0),ex=I('ut',1.,10)<0,mh=100)
add('UT Bot (1, ATR 10) buy above 200 EMA, 1:2',ent=new(I('ut',1.,10)>0)&up200,stop=lo5,rr=2)
kc=1.5*I('atr',20); sq_on=(bs*2<kc); mom=I('sqm',20)
add('Squeeze Momentum fires up, sell when it fades',ent=new(~sq_on&(lg(sq_on)==1)&(mom>0)),ex=mom<lg(mom),mh=60)
add('Williams %R out of under -80, above 200 EMA, 1:1.5',ent=xup(I('wpr',14),-80)&up200,stop=lo10,rr=1.5)
add('CCI crosses over 100, sell under 0',ent=xup(I('cci',20),100),ex=I('cci',20)<0,mh=100)
add('CCI back over -100, above 200 EMA, 1:1.5',ent=xup(I('cci',20),-100)&up200,stop=lo10,rr=1.5)
add('MFI under 20, sell over 80',ent=new(m['mfi']<20),ex=m['mfi']>80,sl=.10,mh=60)
add('Awesome Oscillator crosses zero above 200 EMA, 1:1.5',ent=xup(I('ao'),0)&up200,stop=lo10,rr=1.5)
add('OBV over its 20 EMA + price over 50 EMA, 1:1.5',ent=xup(I('obv'),I('obve',20))&(c>e(50)),stop=lo10,rr=1.5)
add('Chaikin money flow over 0.05 + price over 50 EMA, 1:1.5',ent=xup(I('cmf',20),.05)&(c>e(50)),stop=lo10,rr=1.5)
# --- trend and breakout videos
hh20,hh55,hh252=lg(I('hh',20)),lg(I('hh',55)),lg(I('hh',252)); ll10,ll20=lg(I('ll',10)),lg(I('ll',20)); N20=I('atr',20)
add('Turtle 20-day breakout, sell at 10-day low, stop 2 ATR',ent=new(c>hh20),ex=c<ll10,stop=c-2*N20,mh=250)
add('Turtle 55-day breakout, sell at 20-day low, stop 2 ATR',ent=new(c>hh55),ex=c<ll20,stop=c-2*N20,mh=250)
add('52-week high breakout on 1.5x volume, trail 50-day',ent=new(c>hh252)&(vr>1.5),ex=c<s_(50),sl=.08,mh=250)
add('200-day average cross up, sell on cross down',ent=xup(c,s_(200)),ex=c<s_(200),mh=2000)
tt=(c>s_(150))&(c>s_(200))&(s_(150)>s_(200))&(s_(200)>lg(s_(200),21))&(s_(50)>s_(150))&(c>s_(50))&(c>1.3*I('ll',252))&(c>.75*I('hh',252))
rs=pct(np.where(E,m['mom12'],np.nan),E) if 'pct' in globals() else None
tight=(I('hh',10)-I('ll',10))/c; 
add('Minervini trend template + tight base breakout, 1:3',ent=new(tt&(c>lg(I('hh',10)))&(lg(tight)<.08)&(vr>1.4)),sl=.07,tp=.21,mh=60)
add('trend template breakout, +20% / -7% (O\'Neil)',ent=new(tt&(c>hh55)&(vr>1.4)),sl=.07,tp=.20,mh=60)
add('Qullamaggie breakout, trail 10-day average',ent=new((c/lg(I('ll',63))-1>.30)&(lg(tight)<.10)&(c>lg(I('hh',10)))&(c>s_(20))&(s_(10)>s_(20))),ex=c<s_(10),stop=l,mh=100)
add('episodic pivot: gap up 5%+ on 3x volume, trail 20-day',ent=(o/pc-1>.05)&(vr>3)&(c>o),ex=c<s_(20),stop=l,mh=100)
add('pullback to the 20 EMA in an uptrend, 1:2',ent=(e(20)>e(50))&(e(50)>e(200))&(l<=e(20))&(c>e(20))&green,stop=np.minimum(l,lg(l))-.1*A14,rr=2)
add('pullback to the 50-day in an uptrend, 1:2',ent=(s_(50)>s_(200))&(l<=s_(50))&(c>s_(50))&green,stop=l-A14*.5,rr=2)
box=(lg(I('hh',20),1)-lg(I('ll',20),1))/pc
add('Darvas box: new high out of a box under 12%, stop at box low',ent=new((c>hh20)&(box<.12)&(c>.95*I('hh',252))),ex=c<ll20,stop=ll20,mh=250)
add('monthly momentum: top 3 of the pool, hold a month',ent=(pct(np.where(E,m['mom12'],np.nan),E)>.97)&(MON!=np.append(MON[1:],''))[:,None],mh=21)
# --- mean reversion videos
ab=c>s_(200); r2=I('rsi',2); s5=s_(5); ibs=(c-l)/rng
add('RSI(2) under 10 above 200-day, sell above 5-day',ent=(r2<10)&ab,ex=c>s5,mh=30)
add('RSI(2) under 5 above 200-day, sell above 5-day',ent=(r2<5)&ab,ex=c>s5,mh=30)
add('RSI(10) under 30 above 200-day, sell RSI over 40',ent=(I('rsi',10)<30)&ab,ex=I('rsi',10)>40,mh=10)
add('RSI(3) under 20 above 200-day, sell RSI over 80',ent=(I('rsi',3)<20)&ab,ex=I('rsi',3)>80,mh=30)
cum=r2+lg(r2)
add('cumulative RSI(2) under 35, sell RSI(2) over 65',ent=(cum<35)&ab,ex=r2>65,mh=30)
add('double 7s: 7-day low above 200-day, sell at 7-day high',ent=(c<=I('lc',7))&ab,ex=c>=I('hc',7),mh=40)
add('IBS under 0.2, sell when it closes over yesterday\'s high',ent=(ibs<.2)&ab,ex=c>lg(h),mh=10)
add('3 down days above 200-day, sell first up close',ent=(I('down')>=3)&ab,ex=c>pc,mh=10)
add('4 down days above 200-day, sell above 5-day',ent=(I('down')>=4)&ab,ex=c>s5,mh=20)
add('close under lower Bollinger above 200-day, sell at middle',ent=(c<bl)&ab,ex=c>bm,mh=30)
add('3% under the 5-day above 200-day, sell above 5-day',ent=(c/s5-1<-.03)&ab,ex=c>s5,mh=20)
add('Williams %R(2) under -90 above 200-day, sell over -30',ent=(I('wpr',2)<-90)&ab,ex=I('wpr',2)>-30,mh=20)
# --- price action videos
pr=lambda x,n=1:lg(x,n); bull_eng=(pr(red)==1)&green&(c>=pr(o))&(o<=pr(c))&(body>pr(body)); trend=c>s_(50)
add('bullish engulfing at a 10-day low, above 200-day, 1:2',ent=bull_eng&(np.minimum(l,pr(l))<=lo10)&ab,stop=np.minimum(l,pr(l)),rr=2)
ham=((np.minimum(o,c)-l)>2*body)&((h-np.maximum(o,c))<.3*rng)&(l<=lo10)
add('hammer at a 10-day low, above 200-day, 1:2',ent=ham&ab,stop=l,rr=2)
ms=(pr(red,2)==1)&(pr(body,2)>.6*pr(rng,2))&(pr(body)<.35*pr(rng))&green&(c>(pr(o,2)+pr(c,2))/2)
add('morning star, above 200-day, 1:2',ent=ms&ab,stop=np.minimum(l,np.fmin(pr(l),pr(l,2))),rr=2)
add('three white soldiers, 1:1.5',ent=green&(pr(green)==1)&(pr(green,2)==1)&(c>pr(c))&(pr(c)>pr(c,2))&(body>.5*rng)&(pr(body)>.5*pr(rng))&(pr(body,2)>.5*pr(rng,2)),stop=pr(l,2),rr=1.5)
ins=(h<pr(h))&(l>pr(l))
add('inside day breaks up, above 50-day, 1:2',ent=(pr(ins)==1)&(c>pr(h,2))&trend,stop=pr(l,2),rr=2)
nr7=(rng<=I('rngmin',7))
add('NR7 breakout, above 50-day, 1:2',ent=(pr(nr7)==1)&(c>pr(h))&trend,stop=pr(l),rr=2)
sweep=(l<pr(lo10))&(c>pr(lo10))&green
add('sweep of the 10-day low and close back above, 1:2',ent=sweep,stop=l,rr=2)
add('sweep of the 10-day low, above 200-day, 1:2',ent=sweep&ab,stop=l,rr=2)
swl=pr(I('ll',20)); 
fvg_up=(l>pr(h,2))&(pr(c)>pr(o))&(pr(body)>1.2*pr(A14)); zone_t=np.full((T,S),nan); zone_b=np.full((T,S),nan)
@njit(cache=True)
def zones(C,L,H,f,top,bot,keep):
    """the newest bullish gap stays on the chart for `keep` days or until a close under it; signal = first dip into it that closes above its bottom"""
    T,S=C.shape; sig=np.zeros((T,S),np.bool_); st=np.full((T,S),np.nan)
    for s in range(S):
        a=-1; tp=bt=0.0
        for t in range(T):
            if np.isnan(C[t,s]): continue
            if a>=0 and t-a<=keep:
                if C[t,s]<bt: a=-1
                elif L[t,s]<=tp and t>a: sig[t,s]=True; st[t,s]=bt; a=-1
            elif a>=0: a=-1
            if f[t,s]: a=t; tp=top[t,s]; bt=bot[t,s]
    return sig,st
zs,zb=zones(C,L,H,fvg_up,l,np.nan_to_num(pr(h,2)),20)
add('fair value gap: first dip into it, above 50-day, 1:2',ent=zs&trend,stop=zb-.1*A14,rr=2)
ob=(pr(red)==1)&(c>pr(h))&(body>1.5*A14); zs2,zb2=zones(C,L,H,ob,np.nan_to_num(pr(h)),np.nan_to_num(pr(l)),30)
add('order block: first return to it, above 50-day, 1:2',ent=zs2&trend,stop=zb2-.1*A14,rr=2)
brk=new(c>hh55); zs3,zb3=zones(C,L,H,brk,np.nan_to_num(hh55)*1.005,np.nan_to_num(hh55)*.98,20)
add('break and retest of a 55-day high, 1:2',ent=zs3,stop=zb3,rr=2)
sw=lg(I('hh',60)); fz=m['fib60']; hold=(fz>=.5)&(fz<=.65)&(np.nan_to_num(M['swing60'])==1)
add('Fibonacci golden zone 0.5-0.65, green day, goal the old high',ent=hold&green&trend,stop=I('ll',60),rr=1.5)
dbl=(abs(lo10/lg(I('ll',20),15)-1)<.02)&(c>lg(I('hh',15)))
add('double bottom breaks its neckline, 1:2',ent=new(dbl),stop=lo10,rr=2)
if __name__=='__main__':
    import sys; ks=list(F); a,b=int(sys.argv[1]),int(sys.argv[2]); print(len(ks),'rules'); table([(k,F[k]) for k in ks[a:b]])
