"""Day trades that can be judged on daily bars, so 17 years instead of 10 months: in during the day, out at that day's close (or overnight). Top 100 most-traded stocks of the day before."""
from yt_core import *
pE=np.vstack([np.zeros((1,S),bool),E[:-1]]); pc=lg(C); ph,pl=lg(H),lg(L); day=O/pc-1; oc=C/O-1; ok=pE&np.isfinite(oc)&np.isfinite(day)
atr=lg(I('atr',14)); s20=lg(I('sma',20)); s200=lg(I('sma',200)); r2=lg(I('rsi',2)); cost=(2*COST)[:,None]*np.ones((T,S))
def row(nm,sel,ret):
    s=f'{nm:62s}|'
    for lo,hi in HALF:
        i=sel[lo:hi+1]&np.isfinite(ret[lo:hi+1])&(abs(ret[lo:hi+1])<.6); y=ret[lo:hi+1][i]*1e4; d=np.where(i)[0]; k=cost[lo:hi+1][i]*1e4
        if len(y)<50: s+=f'{"too few":>43s} |'; continue
        n=np.bincount(d,minlength=hi-lo+1); q=np.bincount(d,y,minlength=hi-lo+1); u=q[n>0]/n[n>0]; s+=f"{len(y):8d} {np.mean(y-k>0)*100:4.0f}% {y.mean():+7.1f} {(y-k).mean():+7.1f} {u.mean()/u.std()*np.sqrt(len(u)):+5.1f} |"
    print(s,flush=True)
print(f"{'bps per trade':62s}|"+''.join(f" {p[0][:4]}-{p[1][2:4]}: trades  win  before   after cost  t |" for p in (P1,P2)))
row('buy every close, sell the next open (overnight)',ok,day); row('buy every open, sell the close (day trading, nothing chosen)',ok,oc)
up=pc>s200
for g in (.01,.02,.04): row(f'gap up {g*100:g}%+: buy the open, sell the close',ok&(day>g),oc)
for g in (.01,.02,.04): row(f'gap down {g*100:g}%+: buy the open, sell the close',ok&(day<-g),oc)
row('gap down 2%+ but above its 200-day: buy open, sell close',ok&(day<-.02)&up,oc)
q=np.maximum(O,ph); row('break of yesterday\'s high: buy there, sell the close',ok&(H>ph),C/q-1); row('same, stock above its 20-day and 200-day',ok&(H>ph)&(pc>s20)&up,C/q-1)
for k in (.5,1.): lv=O+k*atr; row(f'volatility breakout: open + {k:g} x daily range, sell the close',ok&(H>lv),C/lv-1)
row('dip day trade: RSI(2) under 10, above 200-day, open to close',ok&(r2<10)&up,oc); row('the live screener\'s picks: open to close only',ok&(np.vstack([np.zeros((1,S),bool),LIVE_ON[:-1]])),oc)
row('the live screener\'s picks: the night before only',ok&(np.vstack([np.zeros((1,S),bool),LIVE_ON[:-1]])),day)
lv=pl; row('buy a drop to yesterday\'s low, sell the close',ok&(L<pl),C/np.minimum(O,pl)-1)
row('strong yesterday (up 5%+): buy the open, sell the close',ok&(lg(M['ret1'].astype(float))>.05),oc)
