import json,sys,numpy as np; sys.path.insert(0,'/home/user/content-agent/trading/research/stocks')
from strat import *
D='/root/.claude/projects/-home-user-content-agent/d956226e-0b4a-51e7-b762-fc7cf8ebea77/tool-results/mcp-robinhood-get_equity_historicals-'
ix={str(s):i for i,s in enumerate(syms)}; dx={str(d):i for i,d in enumerate(dates)}; P=np.full((T,S,6),np.nan,np.float32); bad=n=miss=0
for f in ('iynyvbstmsri','xbhoqxchsuis','cnukiealahrm'):
    for r in json.load(open(D+f+'.txt'))['data']['results']:
        s=ix[r['symbol']]; day={}
        for b in r['bars']:
            if not b.get('interpolated'): day.setdefault(b['begins_at'][:10],[]).append((b['begins_at'][11:16],float(b['open_price'])))
        for d,v in day.items():
            if d not in dx: continue
            t=dx[d]; v.sort(); h0=14 if '2026-03-08'<=d<'2026-11-01' else 15       # 10:00 New York time
            for h,p in v:
                k=int(h[:2])-h0
                if 0<=k<6: P[t,s,k]=p
            lo,hi=M['l'][t,s],M['h'][t,s]; q=P[t,s]; q=q[~np.isnan(q)]; n+=len(q); bad+=((q<lo*.998)|(q>hi*1.002)).sum()
print('hourly prices',n,'outside that day\'s low-high range:',bad); full=(~np.isnan(P)).sum(2); print('stock-days with 6 checks',(full==6).sum(),'with fewer',((full>0)&(full<6)).sum(),'days',(full.max(1)>0).sum())
np.save('hourly.npy',P)
