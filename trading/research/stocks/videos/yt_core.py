"""Tester for the rules taken from YouTube videos. Decide on the close, buy at the next open, top 100 most-traded stocks of that day, costs and next-day cash as in the live study.
Three views: every signal as its own trade (against buying any pool stock on any day with the same exits), a three-position account, and an account where the live rule goes first
and the video rule only fills empty slots."""
from yt_ind import *
nan=np.nan; NOSTOP=np.full((T,S),nan); NOEX=np.zeros((T,S),bool); LIVE_ON=~np.isnan(SC); E=E.astype(bool)
@njit(cache=True)
def _yev(O,H,L,C,ent,ex,stop,rr,tp,sl,mh,order,trp,tra,atr,goal,slip,t0,t1):
    """stop[t,s]: price set at the signal; sl: per cent under cost; rr: target as a multiple of the risk; tp: per cent target.
    order: stop and target fill during the day (stop first if both could have). Otherwise they are judged on the close and sold at the next open."""
    out=np.empty((2000000,6)); n=0; T,S=C.shape
    for t in range(t0,t1):
        for s in range(S):
            if not ent[t,s] or np.isnan(O[t+1,s]): continue
            px=O[t+1,s]*(1+slip[t+1]); lo=stop[t,s]
            if np.isnan(lo) and not np.isnan(sl): lo=px*(1-sl)
            if not np.isnan(lo) and lo>=px: continue
            up=px*(1+tp) if not np.isnan(tp) else (px+rr*(px-lo) if not (np.isnan(rr) or np.isnan(lo)) else 1e18)
            if not np.isnan(goal[t,s]):
                up=goal[t,s]
                if up<=px: continue
            if np.isnan(lo): lo=-1.0
            h=0; u=t; r=np.nan; w=0; hc=px; ln=-1.0
            while True:
                u+=1
                if u>=T-1: break
                if np.isnan(C[u,s]): continue
                h+=1
                if order:
                    if L[u,s]<=lo: r=(min(O[u,s],lo) if h>1 else lo)*(1-slip[u])/px-1; w=2; break
                    if H[u,s]>=up: r=(max(O[u,s],up) if h>1 else up)/px-1; w=1; break
                hc=max(hc,C[u,s])
                if trp>0: ln=max(ln,hc*(1-trp))
                if tra>0 and not np.isnan(atr[u,s]): ln=max(ln,hc-tra*atr[u,s])
                w=1 if (not order and C[u,s]>up) else 2 if ((not order and C[u,s]<lo) or C[u,s]<ln) else 3 if ex[u,s] else 4 if h>=mh else 0
                if w>0:
                    v=u+1
                    while v<T-1 and np.isnan(O[v,s]): v+=1
                    if not np.isnan(O[v,s]): r=O[v,s]*(1-slip[v])/px-1; u=v
                    break
            if np.isnan(r): continue
            out[n,0]=t; out[n,1]=s; out[n,2]=r*100; out[n,3]=h; out[n,4]=w; out[n,5]=u; n+=1
            if n>=len(out): return out[:n]
    return out[:n]
def D_(d): return dict(dict(ent=None,ex=NOEX,stop=NOSTOP,rr=nan,tp=nan,sl=nan,mh=60,order=True,trp=0.,tra=0.,atr=NOSTOP,goal=NOSTOP,rank=None),**d)
def ev(d,ent=None,per=(P1[0],P2[1])):
    q=D_(d); t0,t1=span(*per); return _yev(O,H,L,C,(q['ent'] if ent is None else ent)&E,q['ex'],q['stop'],float(q['rr']),float(q['tp']),float(q['sl']),q['mh'],q['order'],float(q['trp']),float(q['tra']),q['atr'],q['goal'],COST,t0,t1)
HALF=[span(*p) for p in (P1,P2)]
def edge(A,B,lo,hi):
    """signal trades A against any-day trades B with the same exits: trades, win rate, average, the same for B, and a t-value of the gap that counts each month once"""
    a=A[(A[:,0]>=lo)&(A[:,0]<=hi)]; b=B[(B[:,0]>=lo)&(B[:,0]<=hi)]
    if len(a)<20: return None
    day=np.full(T,np.nan); u,c=np.unique(b[:,0].astype(int),return_inverse=True); day[u]=np.bincount(c,b[:,2])/np.bincount(c)      # same-day average: takes the market's mood out
    x=a[:,2]-day[a[:,0].astype(int)]; x=np.where(np.isnan(x),0,x); _,g_=np.unique(MON[a[:,0].astype(int)],return_inverse=True); se=np.sqrt((np.bincount(g_,x-x.mean())**2).sum())/len(x)
    return len(a),(a[:,2]>0).mean()*100,a[:,2].mean(),(b[:,2]>0).mean()*100,b[:,2].mean(),x.mean(),x.mean()/se,a[:,3].mean()
def table(R,ev_only=False):
    print(f"{'':46s}|"+''.join(f" {p[0][:4]}-{p[1][2:4]}: trades  win  avg%  days | any day: win  avg% | edge%    t |" for p in (P1,P2)))
    for nm,d in R:
        A=ev(d); q=D_(d); x=q['stop'][E]                                  # any-day trades need a stop too: where the rule only has one at its signals, use its usual distance
        if np.isfinite(x).mean()<.5 and np.isfinite(x).any(): i=q['ent']&E&np.isfinite(q['stop']); d={**d,'stop':C*(1-np.median((1-q['stop']/C)[i]))}
        if np.isfinite(q['goal']).any(): i=q['ent']&E&np.isfinite(q['goal']); d={**d,'goal':C*(1+np.median((q['goal']/C-1)[i]))}       # same for targets
        B=ev(d,ent=np.ones((T,S),bool)); s=f'{nm:46s}|'
        for lo,hi in HALF:
            r=edge(A,B,lo,hi); s+=' '*76+'|' if r is None else f" {r[0]:15d} {r[1]:4.0f} {r[2]:+5.2f} {r[7]:5.1f} | {r[3]:12.0f} {r[4]:+5.2f} | {r[5]:+5.2f} {r[6]:+4.1f} |"
        print(s,flush=True)
@njit(cache=True)
def _acct(O,H,L,C,cA,cB,drop,exA,exB,stop,rr,tp,sl,mhB,order,trp,tra,atr,goal,size,sizeB,t0,t1,maxpos,maxB,slip,tpA,slA,mhA):
    """cA: the live rule's candidates (go first), cB: the video rule's candidates (fill what is left, at most maxB of them). Each position keeps its own exits."""
    cash,uns=1.0,0.0; ps=np.full(maxpos,-1); sh=np.zeros(maxpos); px=np.zeros(maxpos); held=np.zeros(maxpos,np.int64); last=np.zeros(maxpos); why=np.zeros(maxpos,np.int64); ty=np.zeros(maxpos,np.int64); lo=np.zeros(maxpos); up=np.zeros(maxpos); hc=np.zeros(maxpos); ln=np.zeros(maxpos)
    n=t1-t0+1; eq=np.zeros(n); inv=np.zeros(n); tr=np.zeros((60000,5)); nt=0
    for t in range(t0,t1+1):
        cash+=uns; uns=0.0; val=0.0; npos=0; nb=0
        for i in range(maxpos):
            if ps[i]>=0: val+=sh[i]*last[i]; npos+=1; nb+=ty[i]
        eqo=cash+val
        for i in range(maxpos):
            s=ps[i]
            if s>=0 and why[i]>0 and not np.isnan(O[t,s]):
                p=O[t,s]*(1-slip[t]); uns+=sh[i]*p; tr[nt,0]=p/px[i]-1; tr[nt,1]=why[i]; tr[nt,2]=t; tr[nt,3]=ty[i]; tr[nt,4]=held[i]; nt+=1; ps[i]=-1; why[i]=0; npos-=1; nb-=ty[i]
        if t>t0:
            for k in range(2):
                cand=cA if k==0 else cB; stopn=False
                for j in range(cand.shape[1]):
                    if npos>=maxpos or (k==1 and nb>=maxB): break
                    s=cand[t-1,j]
                    if s<0: break
                    if drop[s] or np.isnan(O[t,s]): continue
                    dup=False
                    for i in range(maxpos):
                        if ps[i]==s: dup=True
                    if dup: continue
                    p=O[t,s]*(1+slip[t]); a0=-1.0; b0=1e18
                    if k==1:
                        a0=stop[t-1,s]
                        if np.isnan(a0): a0=p*(1-sl) if not np.isnan(sl) else -1.0
                        if a0>=p: continue
                        b0=p*(1+tp) if not np.isnan(tp) else (p+rr*(p-a0) if (not np.isnan(rr) and a0>0) else 1e18)
                        if not np.isnan(goal[t-1,s]):
                            b0=goal[t-1,s]
                            if b0<=p: continue
                    want=eqo/maxpos*(size[t-1,s] if k==0 else sizeB[t-1,s]); a=min(cash,want)
                    if a<want/2*.999: stopn=True; break
                    i=0
                    while ps[i]>=0: i+=1
                    ps[i]=s; px[i]=p; sh[i]=a/p; cash-=a; held[i]=0; last[i]=O[t,s]; why[i]=0; ty[i]=k; lo[i]=a0; up[i]=b0; hc[i]=p; ln[i]=-1.0; npos+=1; nb+=k
                if stopn: break
        val=0.0
        for i in range(maxpos):
            s=ps[i]
            if s<0: continue
            held[i]+=1
            if not np.isnan(C[t,s]):
                if ty[i]==1 and order:
                    q=-1.0; w=0
                    if L[t,s]<=lo[i]: q=(min(O[t,s],lo[i]) if held[i]>1 else lo[i])*(1-slip[t]); w=2
                    elif H[t,s]>=up[i]: q=max(O[t,s],up[i]) if held[i]>1 else up[i]; w=1
                    if q>0: uns+=sh[i]*q; tr[nt,0]=q/px[i]-1; tr[nt,1]=w; tr[nt,2]=t; tr[nt,3]=1; tr[nt,4]=held[i]; nt+=1; ps[i]=-1; why[i]=0; continue
                last[i]=C[t,s]; g=C[t,s]/px[i]-1
                if ty[i]==0: w=3 if (exA[t,s] or held[i]>=mhA) else 1 if g>tpA else 2 if g<-slA else 0
                else:
                    hc[i]=max(hc[i],C[t,s])
                    if trp>0: ln[i]=max(ln[i],hc[i]*(1-trp))
                    if tra>0 and not np.isnan(atr[t,s]): ln[i]=max(ln[i],hc[i]-tra*atr[t,s])
                    w=1 if (not order and C[t,s]>up[i]) else 2 if ((not order and C[t,s]<lo[i]) or C[t,s]<ln[i]) else 3 if exB[t,s] else 4 if held[i]>=mhB else 0
                if w>0: why[i]=w
            val+=sh[i]*last[i]
        eq[t-t0]=cash+uns+val; inv[t-t0]=val/(cash+uns+val)
    return eq,tr[:nt],inv
NOC=np.full((T,1),-1,np.int64); RANK=np.nan_to_num(M['mom12'].astype(float),nan=-9.)
def candm(ent,rank=None): return cands(np.where(ent&E,RANK if rank is None else rank,np.nan))
def acct(a,b,d=None,drop=NODROP,live=False,maxpos=3,maxB=99,rank=None,size=SZ,cost=1.,_c={}):
    q=D_(d or dict(ent=NOEX)); rank=q['rank'] if rank is None else rank; t0,t1=span(a,b); k=(id(q['ent']),id(rank))
    if k not in _c: _c.clear(); _c[k]=(q['ent'],candm(q['ent'],rank))
    return _acct(O,H,L,C,CAND if live else NOC,_c[k][1],drop,EX,q['ex'],q['stop'],float(q['rr']),float(q['tp']),float(q['sl']),q['mh'],q['order'],float(q['trp']),float(q['tra']),q['atr'],q['goal'],SZ,size,t0,t1,maxpos,maxB,COST*cost,.04,.10,20)
def accts(R,n=16,seed=5,live=False,maxB=99,head=True,rank=None,periods=(P1,P2),size=SZ,out_=None):
    r=np.random.default_rng(seed); D=[(r.random(S)<.15)|(NODROP if out_ is None else out_) for _ in range(n)]; res={}
    if head: print(f"{'':46s}|"+''.join(f" {p[0][:4]}-{p[1][2:4]}: %/yr  win  drop  tr/yr  in use  Shrp better |" for p in periods))
    ref=[np.array([(lambda e:(e[-1]**(252/len(e))-1)*100)(acct(*p,None,drop=d,live=True)[0]) for d in D]) for p in periods]
    for nm,d in R:
        s=f'{nm:46s}|'
        for p,rf in zip(periods,ref):
            Z=[]
            for dr in D: e,tr,iv=acct(*p,d,drop=dr,live=live,maxB=maxB,rank=rank,size=size); Z.append(np.r_[summ(e,tr),sharpe(e),iv.mean()*100])
            Z=np.array(Z); m=Z.mean(0); s+=f"{m[0]:+16.1f} {m[1]:4.0f} {m[5]:+5.0f} {m[6]:6.0f} {m[9]:6.0f}% {m[8]:5.2f} {np.mean(Z[:,0]>rf)*100:5.0f}% |"; res.setdefault(nm,[]).append(Z)
        print(s,flush=True)
    return res
LIVE_D=dict(ent=LIVE_ON,ex=EX,tp=.04,sl=.10,mh=20,order=False)
if __name__=='__main__':
    a=ev(LIVE_D); b=allev(); print('every signal, same trades as the study engine:',len(a),len(b),'largest gap',np.abs(np.sort(a[:,2])-np.sort(b[:,2]*100)).max() if len(a)==len(b) else None)
    x=g(P1[0],P2[1]); y=acct(P1[0],P2[1],None,live=True); z=acct(P1[0],P2[1],LIVE_D,rank=SC); print('account, live rule in the first and in the second seat:',abs(x[0][-1]/y[0][-1]-1)<1e-9,abs(x[0][-1]/z[0][-1]-1)<1e-9,len(x[1]),len(y[1]),len(z[1]),'money at work %.0f%%'%(y[2].mean()*100))
    table([('live rule',LIVE_D)]); accts([('live rule',LIVE_D)],rank=SC)
