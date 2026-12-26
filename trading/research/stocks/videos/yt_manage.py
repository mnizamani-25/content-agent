"""The risk and trade-management rules from the videos, each as one change to the live bot. python3 yt_manage.py exits|size|brakes [reruns]"""
from yt_core import *
@njit(cache=True)
def _man(O,H,L,C,cand,drop,exitsig,size,t0,t1,slip,maxpos,maxhold,tpc,slc,atr10,kstop,ktgt,atr20,ktrail,trailp,be,after,s20,half,first,addup,adddn,newday,lossn,lossmode,pausedays,allow,weekcap,monthcap,wk,mo,flip,kelly):
    """after: 0 sell at the target; 1 past the target wait for a close under the 20-day average; 2 wait for a close under the previous low.
    half: sell half at the target. first: share of the slot bought at once, the rest after a close addup over / adddn under the first price.
    lossn/lossmode: after that many losses in a row 1 = pause, 2 = half size until a win. flip: a third of the size after a win. kelly: half Kelly from the last 100 trades."""
    cash,uns=1.0,0.0; ps=np.full(maxpos,-1); sh=np.zeros(maxpos); px=np.zeros(maxpos); p0=np.zeros(maxpos); held=np.zeros(maxpos,np.int64); last=np.zeros(maxpos); why=np.zeros(maxpos,np.int64)
    hc=np.zeros(maxpos); hh=np.zeros(maxpos); a10=np.zeros(maxpos); bee=np.zeros(maxpos,np.bool_); past=np.zeros(maxpos,np.bool_); halfd=np.zeros(maxpos,np.bool_); back=np.zeros(maxpos); add=np.zeros(maxpos,np.bool_); got=np.zeros(maxpos); paid=np.zeros(maxpos)
    n=t1-t0+1; eq=np.zeros(n); inv=np.zeros(n); tr=np.zeros((20000,5)); nt=0; streak=0; lastwin=False; pause=-1; weq=1.0; meq=1.0; mloss=0.0; prevclose=1.0
    for t in range(t0,t1+1):
        cash+=uns; uns=0.0; val=0.0; npos=0
        if t>t0 and wk[t]!=wk[t-1]: weq=prevclose
        if t>t0 and mo[t]!=mo[t-1]: meq=prevclose; mloss=0.0
        for i in range(maxpos):
            if ps[i]>=0: val+=sh[i]*last[i]; npos+=1
        eqo=cash+val
        for i in range(maxpos):
            s=ps[i]
            if s<0 or np.isnan(O[t,s]): continue
            if why[i]==9:                                        # sell half, keep the rest
                p=O[t,s]*(1-slip[t]); uns+=sh[i]/2*p; got[i]+=sh[i]/2*p; sh[i]/=2; halfd[i]=True; why[i]=0
            elif why[i]>0:
                p=O[t,s]*(1-slip[t]); uns+=sh[i]*p; got[i]+=sh[i]*p; r=got[i]/paid[i]-1; tr[nt,0]=r; tr[nt,1]=why[i]; tr[nt,2]=t; tr[nt,3]=s; tr[nt,4]=held[i]; nt+=1
                if r<=0: streak+=1; lastwin=False; mloss+=paid[i]-got[i]
                else: streak=0; lastwin=True; mloss-=got[i]-paid[i]
                if lossn>0 and streak>=lossn and lossmode==1: pause=t+pausedays; streak=0
                ps[i]=-1; why[i]=0; npos-=1; add[i]=False
            elif add[i]:
                a=min(cash,back[i]); add[i]=False; back[i]=0.0
                if a>0: p=O[t,s]*(1+slip[t]); k=a/p; px[i]=(px[i]*sh[i]+a)/(sh[i]+k); sh[i]+=k; cash-=a; paid[i]+=a
        ok=allow[t] and t>pause and not (weekcap>0 and prevclose<weq*(1-weekcap)) and not (monthcap>0 and mloss>=meq*monthcap)
        if t>t0 and ok:
            m=1.0
            if lossn>0 and lossmode==2 and streak>=lossn: m=.5
            if flip and lastwin: m=1/3
            if kelly and nt>=30:
                b=tr[max(0,nt-100):nt,0]; w=b[b>0]; q=b[b<=0]
                if len(q)>0 and len(w)>0: f=len(w)/len(b)-(len(q)/len(b))/(w.mean()/-q.mean()); m=min(1.0,max(0.0,.5*f/-q.mean()*maxpos))
            bought=0
            if m>0:
                for j in range(cand.shape[1]):
                    if npos>=maxpos or bought>=newday: break
                    s=cand[t-1,j]
                    if s<0: break
                    if drop[s] or np.isnan(O[t,s]): continue
                    dup=False
                    for i in range(maxpos):
                        if ps[i]==s: dup=True
                    if dup: continue
                    want=eqo/maxpos*size[t-1,s]*m; a=min(cash,want)
                    if a<want/2*.999: break
                    i=0
                    while ps[i]>=0: i+=1
                    b=a*first; ps[i]=s; px[i]=O[t,s]*(1+slip[t]); p0[i]=px[i]; sh[i]=b/px[i]; cash-=b; back[i]=a-b; paid[i]=b; got[i]=0.0; held[i]=0; last[i]=O[t,s]; why[i]=0; add[i]=False; bee[i]=False; past[i]=False; halfd[i]=False; hc[i]=px[i]; hh[i]=px[i]; a10[i]=atr10[t-1,s]; npos+=1; bought+=1
        val=0.0
        for i in range(maxpos):
            s=ps[i]
            if s<0: continue
            held[i]+=1
            if not np.isnan(C[t,s]):
                c=C[t,s]; last[i]=c; g=c/px[i]-1; hc[i]=max(hc[i],c); hh[i]=max(hh[i],H[t,s]); w=0
                if exitsig[t,s] or held[i]>=maxhold: w=3
                elif slc>0 and g<-slc: w=2
                elif kstop>0 and c<=px[i]-kstop*a10[i]: w=2
                elif trailp>0 and c<hc[i]*(1-trailp): w=2
                elif ktrail>0 and c<hh[i]-ktrail*atr20[t,s]: w=1
                elif bee[i] and g<=0: w=2
                elif past[i]:
                    if (after==1 and c<s20[t,s]) or (after==2 and c<L[t-1,s]): w=1
                elif not halfd[i] and ((tpc>0 and g>tpc) or (ktgt>0 and c>=px[i]+ktgt*a10[i])):
                    if half: w=9
                    elif after>0: past[i]=True
                    else: w=1
                if be>0 and g>=be: bee[i]=True
                if w>0: why[i]=w
                elif back[i]>0 and ((addup>0 and c>=p0[i]*(1+addup)) or (adddn>0 and c<=p0[i]*(1-adddn))): add[i]=True
            val+=sh[i]*last[i]
        prevclose=cash+uns+val; eq[t-t0]=prevclose; inv[t-t0]=val/prevclose
    return eq,tr[:nt],inv
import datetime as DT
WK=np.array([DT.date.fromisoformat(str(d)[:10]).isocalendar()[1]+100*DT.date.fromisoformat(str(d)[:10]).isocalendar()[0] for d in dates]); MO=np.array([int(str(d)[:4])*12+int(str(d)[5:7]) for d in dates])
BASE=dict(cand=CAND,size=SZ,maxpos=3,maxhold=20,tpc=.04,slc=.10,kstop=0.,ktgt=0.,ktrail=0.,trailp=0.,be=0.,after=0,half=False,first=1.,addup=0.,adddn=0.,newday=99,lossn=0,lossmode=0,pausedays=0,allow=np.ones(T,bool),weekcap=0.,monthcap=0.,flip=False,kelly=False,exitsig=EX)
A10=np.nan_to_num(I('atr',10),nan=1e9); A20=np.nan_to_num(I('atr',20),nan=1e9); S20=np.nan_to_num(I('sma',20))
def man(a,b,drop=NODROP,**k):
    q={**BASE,**k}; t0,t1=span(a,b); return _man(O,H,L,C,q['cand'],drop,q['exitsig'],q['size'],t0,t1,COST,q['maxpos'],q['maxhold'],q['tpc'],q['slc'],A10,q['kstop'],q['ktgt'],A20,q['ktrail'],q['trailp'],q['be'],q['after'],S20,q['half'],q['first'],q['addup'],q['adddn'],q['newday'],q['lossn'],q['lossmode'],q['pausedays'],q['allow'],q['weekcap'],q['monthcap'],WK,MO,q['flip'],q['kelly'])
def shadow(p,drop,n,below):
    """buy only while the untouched bot's own account is under / over its n-day average (known the evening before)"""
    e=man(*p,drop=drop)[0]; t0,_=span(*p); a=np.ones(T,bool); m=np.array([e[max(0,i-n+1):i+1].mean() for i in range(len(e))]); s=(e<m) if below else (e>m); s[:n]=True; a[t0+1:t0+len(e)]=s[:-1]; return a
def compare(V,n=40,seed=41,periods=(P1,P2),out_=None):
    r=np.random.default_rng(seed); D=[(r.random(S)<.15)|(NODROP if out_ is None else out_) for _ in range(n)]
    print(f"{'':58s}|"+''.join(f" {p[0][:4]}-{p[1][2:4]}: %/yr  win  avgW  avgL  drop Shrp better |" for p in periods)); Z=np.zeros((len(periods),n,len(V),6))
    for a,p in enumerate(periods):
        for b,d in enumerate(D):
            for c_,(nm,k) in enumerate(V):
                k=dict(k); sh=k.pop('shadow',None)
                if sh: k['allow']=shadow(p,d,*sh)
                e,tr,iv=man(*p,drop=d,**k); x=tr[:,0]; Z[a,b,c_]=((e[-1]**(252/len(e))-1)*100,(x>0).mean()*100,x[x>0].mean()*100,x[x<=0].mean()*100,(e/np.maximum.accumulate(np.r_[1,e])[1:]-1).min()*100,sharpe(e))
    for c_,(nm,_) in enumerate(V):
        print(f'{nm:58s}|'+''.join(f"{Z[a,:,c_,0].mean():+14.1f} {Z[a,:,c_,1].mean():4.0f} {Z[a,:,c_,2].mean():+5.1f} {Z[a,:,c_,3].mean():+5.1f} {Z[a,:,c_,4].mean():+5.0f} {Z[a,:,c_,5].mean():4.2f} {np.mean(Z[a,:,c_,0]>Z[a,:,0,0])*100:5.0f}% |" for a in range(len(periods))),flush=True)
    return Z
L_=('live: +4% / -10% / bounce / 20 days',{})
SETS=dict(
 exits=[L_,('WR01 no stop at all',dict(slc=0.)),('WR02 25% stop',dict(slc=.25)),('WR03 5% stop: cut losers fast',dict(slc=.05)),('WR04 target 10%, stop 10% (1:1)',dict(tpc=.10)),('WR05 no target, let winners run',dict(tpc=0.)),('WR06 stop at 2x ATR(10)',dict(slc=0.,kstop=2.)),
  ('WR07 target at 3x ATR(10)',dict(tpc=0.,ktgt=3.)),('WR06+07 both together',dict(slc=0.,kstop=2.,tpc=0.,ktgt=3.)),('WR08 trail 2x ATR(20) under the high, no target',dict(tpc=0.,ktrail=2.)),('WR09 past +4%: hold until under the 20-day average',dict(after=1)),('WR10 past +4%: hold until under the previous low',dict(after=2)),
  ('WR11 10% stop trails the highest close',dict(slc=0.,trailp=.10)),('WR12 stop to break-even after +2%',dict(be=.02)),('WR13 sell half at +4%, rest later',dict(half=True)),('WR29 time limit 10 days',dict(maxhold=10))],
 size=[L_,('WR14 half now, half after +2% (add to winners)',dict(first=.5,addup=.02)),('WR15 half now, half after -3%',dict(first=.5,adddn=.03)),('WR16 1% risk: a tenth of the account a trade',dict(size=np.full((T,S),.3))),('WR17 2% risk: a fifth of the account a trade',dict(size=np.full((T,S),.6))),
  ('WR18 equal risk by daily range, 1%',dict(size=np.nan_to_num(np.minimum(1,3*.01/(2*A20/C)),nan=.4))),('WR18b equal risk by daily range, 2%',dict(size=np.nan_to_num(np.minimum(1,3*.02/(2*A20/C)),nan=.4))),('WR19 half Kelly from the last 100 trades',dict(kelly=True)),('WR24 a third of the size after a win',dict(flip=True)),('WR28 five smaller positions',dict(maxpos=5)),('WR27 at most one new buy a day',dict(newday=1))],
 brakes=[L_,('WR20 pause 5 days after 3 losses in a row',dict(lossn=3,lossmode=1,pausedays=5)),('WR21 half size after 3 losses, until a win',dict(lossn=3,lossmode=2)),('WR22 buy only while the bot is in a slump (20 days)',dict(shadow=(20,True))),('WR23 buy only while the bot is hot (200 days)',dict(shadow=(200,False))),('WR25 stop for the week after -3%',dict(weekcap=.03)),('WR26 stop for the month after 6% closed losses',dict(monthcap=.06))])
if __name__=='__main__':
    import sys; x=g(P1[0],P2[1]); y=man(P1[0],P2[1]); print('same as the live engine:',abs(x[0][-1]/y[0][-1]-1)<1e-9,len(x[1]),len(y[1])); compare(SETS[sys.argv[1]],n=int(sys.argv[2]) if len(sys.argv)>2 else 40)
