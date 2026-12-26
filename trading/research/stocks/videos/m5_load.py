"""Turn the saved 5-minute answers from Robinhood into one array: day x stock x 78 bars x (open, high, low, close, volume), New York time 9:30 to 16:00."""
import json,glob,os,sys,datetime as D,numpy as np
from zoneinfo import ZoneInfo
R='/root/.claude/projects/-home-user-content-agent/d956226e-0b4a-51e7-b762-fc7cf8ebea77/tool-results/mcp-robinhood-get_equity_historicals-'
F='qqodgulrulqa qvjpiyomijod fghfolfspyvu gxosdukifvsi fpbxvmzxvndb oylozdlzkykq cuohsyzwtntt yhtbugeqhjek cxcvnxhwpiso twqtyaofteww puvtjoxzpugb davzwhmuuaco'.split()
NY=ZoneInfo('America/New_York'); rec={}; info=[]
for f in F:
    d=json.load(open(R+f+'.txt'))['data']; more=d.get('next_end_time'); n=bad=0
    for r in d['results']:
        assert r['interval']=='5minute'
        for b in r['bars']:
            if b.get('interpolated'): bad+=1; continue
            t=D.datetime.fromisoformat(b['begins_at'].replace('Z','+00:00')).astimezone(NY); k=((t.hour-9)*60+t.minute-30)//5
            if not 0<=k<78: bad+=1; continue
            rec.setdefault(r['symbol'],{}).setdefault(t.date().isoformat(),{})[k]=(float(b['open_price']),float(b['high_price']),float(b['low_price']),float(b['close_price']),float(b['volume'])); n+=1
    info.append((f,len(d['results']),n,bad,more)); del d
for i in info: print(i)
syms=['SPY']+sorted(s for s in rec if s!='SPY'); days=sorted({x for s in rec for x in rec[s]}); A=np.full((len(days),len(syms),78,5),np.nan,np.float32)
for j,s in enumerate(syms):
    for i,x in enumerate(days):
        for k,v in rec[s].get(x,{}).items(): A[i,j,k]=v
np.savez_compressed('/tmp/claude-0/s/472803025735/scratchpad/yt/m5/m5.npz',A=A,syms=np.array(syms),days=np.array(days))
nb=(~np.isnan(A[...,3])).sum(2); print(A.shape,days[0],days[-1],'stocks',len(syms)); print('days with fewer than 78 bars for SPY:',[(days[i],int(nb[i,0])) for i in range(len(days)) if nb[i,0]<78]); print('stock-days with missing bars (full days only):',int(((nb<78)&(nb[:,[0]]==78)).sum()),'of',nb.size)
