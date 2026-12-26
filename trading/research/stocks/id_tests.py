"""Ideas from the research, one change at a time on top of the live rule (+4% / -10% on the close). Run: python3 id_tests.py NAME (the functions below)."""
from id_feat import *
from data import OLD
import json
x=m; v=m['vol20']; ADD=dict(extra=.5,scdrop=.05); dip=SPYD['rsi2']<30; dn=SPYD['d200']<0; B=lambda tp,ad,ex_=.5:dict(tpc=tp,extra=ex_,scdrop=ad); r2=m['rsi2']; s5=M['s5'].astype(float)
def positions(): bench([('live: 3 positions',{})]+[(f'{n} positions',dict(maxpos=n)) for n in (1,2,4,5,6,8,10)])
def entries(): bench([('live: buy at the open',{})]+[(f'only if it dips another {y*100:g}% that day',dict(lim=y)) for y in (.005,.01,.02,.03)]+[(f'skip if it opened more than {y*100:g}% up',dict(gapmax=y)) for y in (0.,.01,.02)]
    +[(f'half now, half after a close {y*100:g}% under cost',dict(scale=.5,scdrop=y)) for y in (.03,.05)])
def news(): filt([('skip volume over 1.5x normal',x['rvol']<=1.5),('skip volume over 1.2x normal',x['rvol']<=1.2),('skip a one-day drop over 5%',x['ret1']>-.05),('skip a news-like day in the last 5 days',~anyin(NEWSDAY,5)),
    ('skip a gap down over 2% in the last 3 days',~anyin(GAPDN,3)),('within 10% of the 52-week high',x['hi52']>.9),('within 20% of the 52-week high',x['hi52']>.8),('above its own 200-day average',x['d200']>0),
    ('calm stocks only (under 2.5% a day)',v<.025),('6-month momentum also up',x['mom6']>0)])
def dips(): filt([('deeper dip: RSI2 under 15',r2<15),('deeper dip: RSI2 under 5',r2<5),('closed in the bottom quarter of the day',x['ibs']<.25),('three down days in a row',DN3),('fell more than the market (5 days)',RES5<0),
    ('fell much more than the market (5 days)',RESZ<-1),('fell more than its peers (5 days)',REL5<0),('fell over 3% more than its peers',REL5<-.03),('fell less than its peers (group dip)',REL5>=0),('market above its 200-day average',col(SPYD['d200']>0)),
    ('market above its 50-day average',col(SPYD['d50']>0)),('market dipped too (SPY RSI2 under 30)',col(dip)),('market swings over 15% a year',col(SPYD['vol20']>15))])
def size():
    sz=lambda t,f=.4: np.nan_to_num(np.minimum(1,np.maximum(f,t/v)),nan=f)
    bench([('live: smaller in wilder stocks (2% target)',{}),('same money in every trade',dict(size=np.ones((T,S))))]+[(f'target {y*100:g}% a day',dict(size=sz(y))) for y in (.012,.015,.025,.03)]+[('target 2%, down to a fifth of a slot',dict(size=sz(.02,.2)))]
      +[(f'add half a slot after a close {y*100:g}% under cost',dict(extra=.5,scdrop=y)) for y in (.03,.05,.07)]+[(f'5 positions + half a slot more, {y*100:g}% under',dict(maxpos=5,extra=.5,scdrop=y)) for y in (.03,.05)]
      +[(f'5 slots of 40%: half now, half {y*100:g}% under',dict(maxpos=5,scale=.5,scdrop=y,size=SZ*2)) for y in (.03,.05)])
def market():
    cp=lambda lo,hi,c=dip: np.where(c,hi,lo).astype(np.int64)
    bench([('live: 3 positions any day',{}),('3, but only 1 unless the market dipped too',dict(cap=cp(1,3))),('3, but only 2 unless the market dipped too',dict(cap=cp(2,3))),('4, but only 2 unless the market dipped too',dict(maxpos=4,cap=cp(2,4))),
      ('4, but only 3 unless the market dipped too',dict(maxpos=4,cap=cp(3,4))),('5, but only 3 unless the market dipped too',dict(maxpos=5,cap=cp(3,5))),('half size unless the market dipped too',dict(size=SZ*np.where(dip,1,.5)[:,None])),
      ('two-thirds size unless the market dipped too',dict(size=SZ*np.where(dip,1,.67)[:,None])),('no size cut when the market dipped too',dict(size=np.where(dip[:,None],1,SZ))),('no size cut in a falling market (under 200-day)',dict(size=np.where(dn[:,None],1,SZ))),
      ('half size in a falling market (under 200-day)',dict(size=SZ*np.where(dn,.5,1)[:,None])),('deeper dips only (RSI2<15) unless market dipped',dict(cand=cands(np.where((r2<15)|dip[:,None],SC,np.nan))))])
def exits(): bench([('live: +4% / -10% / RSI2 over 90 / 20 days',{})]+[(f'sell line +{y*100:g}%',dict(tpc=y)) for y in (.01,.02,.03,.05,.06,.08,9.)]+[(f'sell when RSI2 is over {y}',dict(exitsig=r2>y)) for y in (70,80,95)]+[('sell when it closes above its 5-day average',dict(exitsig=C>s5))]
    +[(f'stop at -{y*100:g}%',dict(slc=y)) for y in (.05,.07,.15,.20,9.)]+[(f'time limit {y} days',dict(maxhold=y)) for y in (5,10,40)],n=40)
def fear():
    V,V3=vix(); E=allev(); t=E[:,0].astype(int); y=E[:,2]*100; print('dips by VIX level: trades, average result, win rate')
    for lo,hi in ((0,15),(15,20),(20,30),(30,99)): print(f'  VIX {lo:2d}-{hi}:',' | '.join(f'{p[0][:4]}-{p[1][2:4]} {i.sum():6d} {y[i].mean():+5.2f}% {np.mean(y[i]>0)*100:3.0f}%' for p in (P1,P2) for i in [(V[t]>=lo)&(V[t]<hi)&(t>=span(*p)[0])&(t<=span(*p)[1])]))
    filt([('VIX over 15',col(V>15)),('VIX over 20',col(V>20)),('VIX over 25',col(V>25)),('VIX above its 3-month average',col(V>V3)),('VIX over 1.2x its 3-month average',col(V>1.2*V3)),('VIX under 30',col(V<30))],n=30)
    bench([('live',{}),('smaller when the VIX is over 20',dict(size=SZ*np.minimum(1,20/V)[:,None])),('full size when the VIX is over 20',dict(size=np.where(V[:,None]>20,1,SZ))),('full size when the VIX is over 25',dict(size=np.where(V[:,None]>25,1,SZ))),
      ('full size when VIX over 1.2x its average',dict(size=np.where((V>1.2*V3)[:,None],1,SZ))),('2 positions when VIX under 15, else 3',dict(cap=np.where(V<15,2,3)))],n=40)
def combos():
    V,_=vix(); A=dict(tpc=.02); C_=dict(size=np.where(V[:,None]>20,1,SZ)); D=dict(maxpos=4); F=dict(maxpos=5)
    bench([('live',{}),('A: sell line +2%',A),('B: add half a slot after a close 5% under cost',ADD),('C: full size when the VIX is over 20',C_),('A + B',{**A,**ADD}),('A + C',{**A,**C_}),('B + C',{**ADD,**C_}),('A + B + C',{**A,**ADD,**C_}),
      ('4 positions + B',{**D,**ADD}),('5 positions + B',{**F,**ADD}),('4 positions + A + B',{**D,**A,**ADD}),('5 positions + A + B',{**F,**A,**ADD}),('4 positions + A + B + C',{**D,**A,**ADD,**C_})])
def costs():
    for c in (2,4): print(f'costs {c} times higher ({c*.05:.2f}% each way)'); bench([(n,{**k,'cost':c}) for n,k in (('live',{}),('A: sell line +2%',dict(tpc=.02)),('B: add half a slot',ADD),('A + B',B(.02,.05)),('sell line +1%',dict(tpc=.01)))],n=30)
def cash():
    V,_=vix(); up=np.r_[False,(SPYD['d200']>0)[:-1]]; calm=np.r_[False,(V[:-1]<20)]; pk=lambda c:dict(park=True,mret=np.where(c,MR,0))
    bench([('live',{}),('idle cash in SPY',pk(up|True)),('idle cash in SPY above its 200-day',pk(up)),('idle cash in SPY when VIX under 20',pk(calm)),('A + B',B(.02,.05)),('A + B + SPY above its 200-day',{**B(.02,.05),**pk(up)})],n=40)
def grid():
    print('sell line down the side, add level across: a year 2009-17 / 2018-26 (win rates), average of 24 reruns'); r=np.random.default_rng(3); D=[r.random(S)<.15 for _ in range(24)]
    f=lambda k:' '.join('%5.1f'%y for y in [np.mean([summ(*g(*p,drop=d,**k)[:2])[0] for d in D]) for p in (P1,P2)])+' (%2.0f %2.0f)'%tuple(np.mean([(g(*p,drop=d,**k)[1][:,0]>0).mean()*100 for d in D[:8]]) for p in (P1,P2))
    print('        no adding            '+''.join(f'add at -{a*100:g}%'.ljust(22) for a in (.03,.05,.07)))
    for tp in (.01,.02,.03,.04,.06): print(f'+{tp*100:g}%   ',f(dict(tpc=tp)),' ',' | '.join(f(B(tp,a)) for a in (.03,.05,.07)))
def lists():
    P=json.load(open('../../stock_pool.json')); P=P if isinstance(P,list) else next(q for q in P.values() if isinstance(q,list)); P=[q if isinstance(q,str) else q['symbol'] for q in P]; V=[('live',{}),('add half a slot at -5%',ADD),('+2%',dict(tpc=.02)),('+2%, add half a slot at -5%',B(.02,.05))]
    print('only the 161 stocks the bot trades'); bench(V,n=40,out_=np.array([str(s) not in P for s in syms])); print('\nonly the big companies of 2008 (least hindsight)'); bench(V,n=40,out_=np.array([str(s) not in OLD for s in syms]))
    print('\nrecent years, all stocks'); bench(V,n=40,periods=(('2021-12-22','2026-12-21'),('2025-12-22','2026-12-21'))); r=np.random.default_rng(12); D=[r.random(S)<.5 for _ in range(60)]; print('\nhalf of all stocks taken away at random')
    for p in (P1,P2): a,b=[np.array([summ(*g(*p,drop=d,**k)[:2])[[0,1,5]] for d in D]) for k in ({},ADD)]; print(f'  {p[0][:4]}-{p[1][:4]}: live {a[:,0].mean():+.1f}% {a[:,1].mean():.0f}% won drop {a[:,2].mean():.0f}  extra buy {b[:,0].mean():+.1f}% {b[:,1].mean():.0f}% won drop {b[:,2].mean():.0f}  better in {np.mean(b[:,0]>a[:,0])*100:.0f}%')
# the extra buy on its own: for every passing stock bought and later 5% down on a close (not yet at the -10% stop), what did money added the next morning earn until the exit?
@njit(cache=True)
def addleg(O,C,SC,exitsig,t0,t1,slip,tp,sl,mh,lv):
    out=np.empty((200000,6)); n=0
    for t in range(t0,t1):
        for s in range(C.shape[1]):
            if np.isnan(SC[t,s]) or np.isnan(O[t+1,s]): continue
            px=O[t+1,s]*(1+slip[t+1]); q=0.0; a=0.0; ta=0
            for h in range(1,mh+2):
                u=t+h
                if u>=C.shape[0]-2: break
                if np.isnan(C[u,s]): continue
                g=C[u,s]/px-1
                if exitsig[u,s] or h>=mh or g>tp or g<-sl:
                    v=u+1
                    if np.isnan(O[v,s]): break
                    if a>0: out[n,0]=ta; out[n,1]=s; out[n,2]=O[v,s]*(1-slip[v])/a-1; out[n,3]=v-ta; out[n,4]=t; out[n,5]=O[v,s]*(1-slip[v])/px-1; n+=1
                    break
                if a==0 and g<-lv and not np.isnan(O[u+1,s]): a=O[u+1,s]*(1+slip[u+1]); ta=u+1; px=(px+.5*a)/1.5
    return out[:n]
def extra():
    t0,t1=span(P1[0],P2[1])
    print('money added after a close 5% under cost, every passing stock 2009-2026:')
    for lv in (.03,.05,.07):
        E=addleg(O,C,SC,EX,t0,t1,COST,.04,.10,20,lv); 
        for lo,hi in ((P1[0],P1[1]),(P2[0],P2[1])):
            i=(E[:,0]>=span(lo,hi)[0])&(E[:,0]<=span(lo,hi)[1]); y=E[i,2]*100; mo=MON[E[i,0].astype(int)]; _,q=np.unique(mo,return_inverse=True); cs=np.bincount(q,y-y.mean()); print(f'  add at -{lv*100:g}%  {lo[:4]}-{hi[2:4]}: {i.sum():5d} adds, extra buy earned {y.mean():+.2f}% on average (t {y.mean()/(np.sqrt((cs**2).sum())/len(y)):.1f}), won {np.mean(y>0)*100:.0f}%, held {E[i,3].mean():.1f} days')
    r=np.random.default_rng(8); D=[r.random(S)<.15 for _ in range(40)]
    def book(k):
        R=[]
        for d in D:
            e,tr,iv=g(P1[0],P2[1],drop=d,**k); dd=(e/np.maximum.accumulate(np.r_[1,e])[1:]-1); day=np.diff(np.r_[1,e])/np.r_[1,e[:-1]]; R.append([(e[-1]**(252/len(e))-1)*100,(tr[:,0]>0).mean()*100,tr[:,0].mean()*100,dd.min()*100,iv.mean()*100,day.min()*100,sharpe(e),np.sort(day)[:20].mean()*100])
        return np.mean(R,0)
    print('\n2009-2026, 40 reruns'.ljust(52),'%/yr  win%  avg/trade  worst drop  money at work  worst day  Sharpe  20 worst days')
    for n,k in (('live',{}),('add half a slot at -5%',ADD),('same extra money put in from the start (size x1.12)',dict(size=np.minimum(1,SZ*1.12))),('same extra money from the start (size x1.2)',dict(size=np.minimum(1,SZ*1.2))),('add half a slot at -5%, only when VIX over 20',None)):
        if k is None: continue
        x=book(k); print(n.ljust(51),f'{x[0]:+5.1f}  {x[1]:4.1f}  {x[2]:+8.2f}  {x[3]:+10.0f}  {x[4]:12.0f}%  {x[5]:+9.1f}  {x[6]:6.2f}  {x[7]:+8.2f}')
    yr=np.array([int(str(d)[:4]) for d in dates[t0:t1+1]]); E=[np.array([g(P1[0],P2[1],drop=d,**k)[0] for d in D]) for k in ({},ADD)]; print('\nyear by year: live, with the extra buy'); out=[]
    for y in np.unique(yr):
        i=np.where(yr==y)[0]; f=lambda e:np.mean(e[:,i[-1]]/(e[:,i[0]-1] if i[0] else 1)-1)*100; out.append((y,f(E[0]),f(E[1])))
    print('  '.join(f'{y}: {a:+.0f}/{b:+.0f}' for y,a,b in out)); print('better in',sum(b>a for _,a,b in out),'of',len(out),'years')
print('==',sys.argv[1],'==',S-1,'stocks'); globals()[sys.argv[1]]()
