"""The price-action and smart-money rule cards (pa01-pa37). Each rule finds its signal bar, stop and target exactly as the card says; stops and targets are judged on the close and sold the next morning."""
from yt_core import *
from yt_ind import _sma,_hi,_lo,_lag,_atr
c,o,h,l=C,O,H,L; s_=lambda n:I('sma',n)
BAD=-1.0
@njit(cache=True)
def _tr1(h,l,c):
    r=h-l; r=r.copy()
    for i in range(1,len(c)): r[i]=max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1]))
    return r
@njit(cache=True)
def _mean(x,n):
    r=np.full(len(x),np.nan); s=0.
    for i in range(len(x)):
        s+=x[i]
        if i>=n: s-=x[i-n]
        if i>=n-1: r[i]=s/n
    return r
@njit(cache=True)
def _piv(h,l,k):
    """bar of the latest swing low and swing high known at each close (k bars lower/higher on both sides), and the ones before"""
    n=len(h); pl=np.full((n,3),-1); ph=np.full((n,3),-1)
    for t in range(1,n):
        pl[t]=pl[t-1]; ph[t]=ph[t-1]; p=t-k
        if p-k>=0:
            a=b=True
            for j in range(p-k,p+k+1):
                if j==p: continue
                if not l[p]<l[j]: a=False
                if not h[p]>h[j]: b=False
            if a: pl[t,2]=pl[t,1]; pl[t,1]=pl[t,0]; pl[t,0]=p
            if b: ph[t,2]=ph[t,1]; ph[t,1]=ph[t,0]; ph[t,0]=p
    return pl,ph
@njit(cache=True)
def _zz(h,l,c,a,m):
    """last confirmed swing high and low by an m x ATR reversal, known at each close"""
    n=len(h); sh=np.full(n,-1); sl=np.full(n,-1); d=1; hi=0; lo=0; H_=-1; L_=-1
    for t in range(n):
        if np.isnan(a[t]): hi=lo=t; continue
        if d==1:
            if h[t]>=h[hi]: hi=t
            if l[t]<=h[hi]-m*a[t]: H_=hi; d=-1; lo=t
        else:
            if l[t]<=l[lo]: lo=t
            if h[t]>=l[lo]+m*a[t]: L_=lo; d=1; hi=t
        sh[t]=H_; sl[t]=L_
    return sh,sl
@njit(cache=True)
def pa(kind,o,h,l,c,v,a,s50,s200,s20,wk,par):
    """returns signal, stop, target (nan = none); par is the card's variable number"""
    n=len(c); E=np.zeros(n); S=np.full(n,np.nan); G=np.full(n,np.nan)
    p2l,p2h=_piv(h,l,2); p5l,p5h=_piv(h,l,5); p3l,p3h=_piv(h,l,3); body=np.abs(c-o); B10=_mean(body,10); zh,zl=_zz(h,l,c,a,2.0); usedto=-1
    if kind==1:      # fair value gap
        for i in range(2,n):
            if np.isnan(s200[i]) or not (l[i]>h[i-2] and l[i]-h[i-2]>=.25*a[i] and c[i]>s200[i]): continue
            for t in range(i+1,min(n,i+21)):
                if l[t]<=l[i]:
                    if c[t]>h[i-2]: E[t]=1; S[t]=h[i-2]-.01
                    break
    if kind in (2,3,6):
        s=1
        while s<n-1:
            q=p2l[s,0]; z=p2h[s,0]
            if q<0 or z<0 or np.isnan(a[s]) or not(l[s]<l[q] and c[s]>l[q]): s+=1; continue
            nxt=s+5
            if kind==6:
                for t in range(s+1,min(n,s+4)):
                    if c[t]<l[s]: break
                    if c[t]>h[s]: E[t]=1; S[t]=l[s]-.01; break
                s=nxt; continue
            if not(h[z]>l[q] and z>=q-30): s=nxt if kind==3 else s+1; continue
            b=-1
            for t in range(s+1,min(n,s+11)):
                if c[t]>h[z]: b=t; break
            if b>0 and kind==2:
                i=-1
                for t in range(min(b+1,n-1),s+1,-1):
                    if l[t]>h[t-2]: i=t; break
                if i>0:
                    k=max(b,i); ok=True
                    for t in range(s+1,k+1):
                        if c[t]<l[s]: ok=False
                    if ok:
                        for t in range(k+1,min(n,k+21)):
                            if c[t]<l[s]: break
                            if l[t]<=l[i] and c[t]>h[i-2]: E[t]=1; S[t]=l[s]-.01; break
            if b>0 and kind==3:
                j=-1
                for t in range(b-1,max(-1,s-6),-1):
                    if c[t]<o[t]: j=t; break
                if j>=0:
                    for t in range(b+1,min(n,b+31)):
                        if l[t]<=h[j]:
                            if c[t]>l[j]: E[t]=1; S[t]=l[j]-.01
                            break
            s=nxt if kind==3 else s+1
    if kind==4:
        for t in range(1,n):
            if l[t]<l[t-1] and c[t]>l[t-1] and c[t]>o[t] and c[t]>s200[t]: E[t]=1; S[t]=l[t]-.01
    if kind==5:
        lo=hi=np.nan; pl_=ph_=np.nan; done=False
        for t in range(n):
            if t==0 or wk[t]!=wk[t-1]: pl_,ph_=lo,hi; lo,hi=l[t],h[t]; done=False
            else: lo=min(lo,l[t]); hi=max(hi,h[t])
            if not done and l[t]<pl_ and c[t]>pl_ and c[t]-l[t]>=.5*(h[t]-l[t]) and c[t]>s200[t]: E[t]=1; S[t]=l[t]-.01; G[t]=ph_; done=True
    if kind==7:
        for k in range(20,n-1):
            q=k-1
            for j in range(k-20,k):
                if l[j]<=l[q] or q==k-1 and l[j]<=l[q]: q=j if l[j]<l[q] or j>q else q
            q=k-1
            for j in range(k-1,k-21,-1):
                if l[j]<l[q]: q=j
            if k-q<4 or not l[k]<l[q]: continue
            if c[k]>l[q]: E[k]=1; S[k]=l[k]-.01
            elif c[k+1]>l[q]: E[k+1]=1; S[k+1]=min(l[k],l[k+1])-.01
    if kind in (8,27):   # close over the last confirmed swing high on a strong bar
        last=0; seen=-1; seenl=-1; up=0
        for t in range(12,n):
            z=zh[t]; q=zl[t]
            if q>=0 and q!=seenl and c[t]<l[q]: last=-1; seenl=q
            if z<0 or z==seen or not c[t]>h[z]: continue
            strong=c[t]-o[t]>=.6*(h[t]-l[t]) and c[t]-o[t]>=1.5*B10[t-1]
            if not strong: 
                seen=z if kind==8 and False else seen
                continue
            choch=last==-1; seen=z; last=1
            if kind==8:
                if q<0: continue
                if par==1 and not choch: continue
                if par==2 and choch: continue
                E[t]=1; S[t]=max(l[q]-.01,c[t]-3*a[t])
            else:
                if not c[t]>s200[t]: continue
                x=z
                for j in range(z,t+1):
                    if l[j]<l[x]: x=j
                g=-1
                for j in range(x,max(-1,x-6),-1):
                    if c[j]<o[j]: g=j; break
                if g<0: continue
                zb=l[g]; zt=o[g] if h[g]-l[g]>1.5*a[g] else h[g]; ok=False
                for i in range(g+2,t+1):
                    if l[i]>h[i-2]:
                        f=True
                        for j in range(i+1,t+1):
                            if l[j]<=h[i-2]: f=False
                        if f: ok=True
                if not ok: continue
                mx=h[g:t+1].max()
                for u in range(t+1,min(n,t+61)):
                    if l[u]<=zt:
                        if c[u]>zb and mx-c[u]>=1.5*(c[u]-zb+.01): E[u]=1; S[u]=zb-.01; G[u]=mx
                        break
                    mx=max(mx,h[u])
    if kind==9:
        for t in range(40,n):
            iw=slice(t-39,t+1); a1=h[iw].argmax(); b1=l[iw].argmin(); hi=h[iw].max(); lo=l[iw].min()
            if b1<a1 and c[t]<=(hi+lo)/2 and c[t]>o[t] and c[t]>h[t-1] and c[t]>s200[t]: E[t]=1; S[t]=lo-.01; G[t]=hi
    if kind in (10,11,12):
        lastA=-1
        for t in range(30,n):
            q=p5l[t,0]
            if q<20 or q==lastA or t-q<2: continue
            A=l[q]; ib=q+1
            for j in range(q+1,t):
                if h[j]>=h[ib]: ib=j
            B=h[ib]
            if kind==10:
                if not B>h[q-20:q].max(): continue
                if l[t]<=B-par*(B-A):
                    if c[t]>=B-(par+.17)*(B-A): E[t]=1; S[t]=A-.01; G[t]=B
                    lastA=q
                continue
            if A<=0 or (B-A)/A<.10 or t-ib>30: continue
            z5=B-(.5 if par==0 else par)*(B-A); z6=B-(.618 if par==0 else par+.10)*(B-A); z7=B-.786*(B-A); mn=l[ib+1:t+1].min() if t>ib else l[t]; f=-1; dead=False
            for j in range(ib+1,t+1):
                if c[j]<z7 or l[j]<z7: dead=True
                if f<0 and l[j]<=z5: f=j
            if dead or f<0 or t-f>10: continue
            if c[t]>h[t-1] and c[t]>o[t] and c[t]>z6 and c[t]<B and c[t]>s200[t]: E[t]=1; S[t]=z7-.01; G[t]=B if kind==11 else A+1.272*(B-A); lastA=q
    if kind==13:
        K_=int(par); 
        for b in range(K_,n):
            K=h[b-K_:b].max()
            if not(c[b]>K and c[b]>o[b] and c[b]>s200[b]): continue
            for t in range(b+1,min(n,b+16)):
                if c[t]<K: break
                if t>=b+2 and l[t]<=1.005*K and c[t]>K and c[t]>o[t]: E[t]=1; S[t]=min(l[t],K)-.5*a[t]; break
    if kind==14:
        done=-1
        for t in range(60,n):
            for w in range(2):
                p1=p5l[t,1] if w==0 else p5l[t,2]; p2=p5l[t,0]
                if p1<0 or p2==done or not(10<=p2-p1<=35) or not(5<=t-p2<=30) or abs(l[p2]-l[p1])>.03*l[p1]: continue
                lo=min(l[p1],l[p2]); M=h[p1+1:p2].max()
                if M<1.08*lo or not c[t]>M: continue
                f=True
                for j in range(p2+5,t):
                    if c[j]>M: f=False
                if f and M+(M-lo)>c[t]: E[t]=1; S[t]=lo-.01; G[t]=M+(M-lo); done=p2
                break
    if kind==15:
        for i in range(7,n):
            m_=i-1
            if not(h[i]<h[m_] and l[i]>l[m_] and c[m_]<c[m_-5] and c[m_]>s200[m_]): continue
            for t in range(i+1,min(n,i+6)):
                if c[t]<l[m_]: break
                if c[t]>h[m_]: E[t]=1; S[t]=l[m_]-.01; break
    if kind in (16,17):
        r=h-l
        for i in range(7,n):
            if not r[i]<r[i-6:i].min(): continue
            if kind==16:
                if par==1 and not c[i]>s200[i]: continue
                E[i]=1; S[i]=c[i]-3*a[i]; continue
            if not c[i]>s200[i]: continue
            for t in range(i+1,min(n,i+6)):
                if c[t]<l[i]: break
                if c[t]>h[i]: E[t]=1; S[t]=min(l[i]-.01,c[t]-a[t]); break
    if kind in (18,20):
        for t in range(20,n):
            if not c[t]>s200[t]: continue
            lw2=l[t] if kind==20 else min(l[t],l[t-1])
            if kind==18:
                if not(s50[t]>s200[t] and c[t-1]<o[t-1] and c[t]>o[t] and o[t]<=c[t-1] and c[t]>o[t-1]): continue
            else:
                rg=h[t]-l[t]; bd=body[t]; lw=min(o[t],c[t])-l[t]; uw=h[t]-max(o[t],c[t])
                if not(rg>=.8*a[t] and lw>=2*bd and lw>=.6*rg and uw<=.15*rg and c[t-1]<c[t-6]): continue
            ok=False
            for j in range(3):
                q=p5l[t,j]
                if q>=t-60 and q>=0 and abs(lw2-l[q])<=.5*a[t] and c[t]>l[q]: ok=True
            if not ok: continue
            tg=h[t-20:t+1].max(); sp=lw2-a[t]
            if tg-c[t]>=c[t]-sp: E[t]=1; S[t]=sp; G[t]=tg
    if kind in (19,36):
        for t in range(3,n):
            if not c[t]>s200[t]: continue
            if kind==19: ok=c[t-1]>o[t-1] and c[t]<o[t] and o[t]>=c[t-1] and c[t]<o[t-1]
            else: ok=c[t-2]>o[t-2] and c[t-1]<o[t-1] and o[t-1]>=c[t-2] and c[t-1]<o[t-2] and c[t]<o[t] and c[t]<c[t-1]
            if ok: E[t]=1; S[t]=c[t]-3*a[t]
    if kind==21:
        for t in range(70,n):
            iw=l[t-60:t-5]; Z=iw.min(); qz=t-60+iw.argmin()
            if not(c[t]>Z and (l[t]<Z or c[t-1]<Z)): continue
            k_=0
            for p in range(t-55,t-10):
                if p==qz: continue
                f=True
                for j in range(p-5,p+6):
                    if j!=p and not l[p]<l[j]: f=False
                if f and l[p]<=1.015*Z: k_+=1
            if k_<1: continue
            if par==1 and not c[t]>s200[t]: continue
            tg=.995*h[t-20:t+1].max()
            if c[t]<tg: E[t]=1; S[t]=min(l[t],l[t-1])-a[t]; G[t]=tg
    if kind in (22,23):
        for t in range(14,n):
            b=body[t-12:t-2].mean()
            if kind==22:
                ok=o[t-2]-c[t-2]>=1.3*b and body[t-1]<=.5*b and max(o[t-1],c[t-1])<c[t-2] and c[t]-o[t]>=b and (par==1 or o[t]>max(o[t-1],c[t-1])) and c[t]>=(o[t-2]+c[t-2])/2 and c[t-2]<c[t-7] and c[t]>s200[t]
                if ok: E[t]=1; S[t]=min(l[t],l[t-1],l[t-2])-.01
            else:
                ok=c[t]>c[t-1]>c[t-2] and o[t-2]<=o[t-1]<=c[t-2] and o[t-1]<=o[t]<=c[t-1] and c[t-3]<c[t-8]
                for j in range(t-2,t+1):
                    if not(c[j]-o[j]>=b and h[j]-c[j]<=.25*(h[j]-l[j])): ok=False
                if ok: E[t]=1; S[t]=max(l[t-2]-.01,c[t]-3*a[t])
    if kind==24:
        for i in range(21,n-1):
            r=h[i]-l[i]
            if not(r>=1.5*a[i-1] and c[i]>o[i] and c[i]-l[i]>=.75*r and v[i]>=1.5*v[i-20:i].mean()): continue
            mx=h[i]; mn=1e18
            for x in range(i+1,min(n-1,i+3)):
                if not(h[x]<=h[i]+.1*r and l[x]>=h[i]-.5*r and h[x]-l[x]<=.5*r): break
                mx=max(mx,h[x]); mn=min(mn,l[x])
                if c[x+1]>mx: E[x+1]=1; S[x+1]=mn-.01; break
    if kind==25:
        P=[-1]
        for t in range(1,n):
            if p5l[t,0]!=p5l[t-1,0]: P.append(p5l[t,0])
            if not(c[t]>o[t] and c[t]>s200[t]): continue
            Q=[q for q in P if q>=0 and q>=t-120]
            best=-1.
            for x in range(len(Q)):
                for y in range(x+1,len(Q)):
                    if Q[y]-Q[x]>=10 and abs(l[Q[x]]-l[Q[y]])<=.015*l[Q[x]]:
                        Z=(l[Q[x]]+l[Q[y]])/2
                        if .98*Z<=l[t]<=1.01*Z and c[t]>Z: best=Z
            if best>0: E[t]=1; S[t]=min(l[t],best)-.5*a[t]
    if kind==26:
        for d in range(8,n):
            if not(h[d]-l[d]>=1.5*a[d-1] and c[d]>o[d] and c[d]>s200[d]): continue
            j=d-1
            while j>d-7 and h[j]-l[j]<=.8*a[j-1]: j-=1
            if d-1-j<2: continue
            zt=h[j+1:d].max(); zb=l[j+1:d].min()
            if not c[d]>zt: continue
            for t in range(d+1,min(n,d+31)):
                if l[t]<=zt:
                    if c[t]>zb: E[t]=1; S[t]=zb-.01
                    break
    if kind==28:
        for t in range(30,n):
            q2=p5h[t,0]; q1=p5h[t,1]
            if q1<0 or not h[q2]<h[q1] or not(10<=q2-q1<=60) or not(5<=t-q2<=40): continue
            sl_=(h[q2]-h[q1])/(q2-q1); tl=h[q2]+(t-q2)*sl_
            if not(c[t]>tl and c[t-1]<=tl-sl_ and c[t]>o[t]) or (par==1 and not c[t]>s200[t]): continue
            f=True
            for j in range(q1,t):
                if c[j]>h[q2]+(j-q2)*sl_: f=False
            if f: E[t]=1; S[t]=max(l[q2:t+1].min()-.01,c[t]-3*a[t])
    if kind==29:
        done=-1
        for t in range(60,n):
            r=p5l[t,0]; h_=p5l[t,1]; a_=p5l[t,2]
            if a_<0 or r==done or not(20<=r-a_<=120) or not(5<=t-r<=30) or l[h_]>.97*min(l[a_],l[r]) or abs(l[a_]-l[r])>.05*l[a_]: continue
            K=h[h_+1:r].max()
            if c[t]<l[r]: done=r; continue
            if c[t]>K:
                done=r
                if K+(K-l[h_])>c[t]: E[t]=1; S[t]=l[r]-.01; G[t]=K+(K-l[h_])
    if kind==30:
        for t in range(66,n):
            if not c[t]>h[t-20:t].max(): continue
            for N in range(60,19,-5):
                w0=t-N; R=h[w0:t].max(); k_=0; lastp=-99; nl=0; ll0=0.; fl=0.; bad=False
                if not c[t]>R or c[w0:t].max()>R: continue
                for p in range(w0+3,t-3):
                    ah=al=True
                    for j in range(p-3,p+4):
                        if j==p: continue
                        if not h[p]>h[j]: ah=False
                        if not l[p]<l[j]: al=False
                    if ah and h[p]>=.985*R and p-lastp>=5: k_+=1; lastp=p
                    if al:
                        if nl==0: fl=l[p]
                        elif l[p]<1.01*ll0: bad=True
                        nl+=1; ll0=l[p]
                if k_>=2 and nl>=2 and not bad:
                    if R+(R-fl)>c[t]: E[t]=1; S[t]=ll0-.01; G[t]=R+(R-fl)
                    break
    if kind==31:
        for t in range(51,n):
            if not c[t]>s200[t] or not c[t]>c[t-1]: continue
            lo=l[t-50:t].min(); hi=h[t-50:t].max(); w=(hi-lo)/50
            if w<=0: continue
            B=np.zeros(50)
            for k in range(t-50,t):
                x=min(49,int((l[k]-lo)/w)); y=min(49,int((h[k]-lo)/w)); B[x:y+1]+=v[k]/(y-x+1)
            i=j=B.argmax(); tot=B.sum(); s=B[i]; poc=lo+(i+.5)*w
            while s<.7*tot:
                u=B[j+1] if j<49 else -1.; d=B[i-1] if i>0 else -1.
                if u>=d: j+=1; s+=u
                else: i-=1; s+=d
            val=lo+i*w
            if c[t-1]<val and c[t]>val and c[t]<poc: E[t]=1; S[t]=l[t-4:t+1].min()-.01; G[t]=poc
    if kind==33:
        for t in range(26,n):
            if not(s20[t]>s20[t-5] and c[t]>s50[t] and h[t]>h[t-1] and c[t]>h[t-1] and c[t]-l[t]>=.5*(h[t]-l[t])): continue
            q=t-20+h[t-20:t].argmax()
            if not 3<=t-q<=15: continue
            st=0; f=False
            for j in range(q+1,t+1):
                if st==0 and h[j]<h[j-1]: st=1
                elif st==1 and h[j]>h[j-1]: st=2
                elif st==2 and h[j]<h[j-1]: st=3
                elif st==3 and h[j]>h[j-1]: f=j==t; break
            if f: E[t]=1; S[t]=l[q:t+1].min()-.01
    if kind==34:
        for t in range(61,n):
            R=h[t-60:t-5].max(); hh=h[t-5:t].max(); ll=l[t-5:t].min(); aa=a[t-1]
            if hh-ll<=1.5*aa and ll>=R-2*aa and c[t-5:t].max()<=R and c[t]>R and c[t]>s200[t]: E[t]=1; S[t]=min(ll,l[t])-a[t]
    if kind==35:
        for t in range(12,n):
            if c[t-1]<o[t-1] and o[t-1]-c[t-1]>=body[t-11:t-1].mean() and c[t]>o[t] and o[t]>=c[t-1] and c[t]<=o[t-1] and c[t]-o[t]<=.5*(o[t-1]-c[t-1]) and c[t-1]<c[t-6] and c[t]>s200[t]: E[t]=1; S[t]=l[t-1]-.01
    if kind==37:
        for i in range(7,n):
            if not(h[i]>h[i-1] and l[i]<l[i-1] and c[i-1]>c[i-6] and c[i-1]>s200[i-1]): continue
            for t in range(i+1,min(n,i+6)):
                if c[t]<l[i]: break
                if c[t]>h[i]: E[t]=1; S[t]=max(l[i]-.01,c[t]-3*a[t]); break
    return E,S,G
import datetime as DT
WK=np.array([DT.date.fromisoformat(str(d)[:10]).isocalendar()[0]*100+DT.date.fromisoformat(str(d)[:10]).isocalendar()[1] for d in dates])
def run(kind,par=0.):
    e=np.zeros((T,S),bool); st=np.full((T,S),nan); g=np.full((T,S),nan)
    for s in range(S):
        i=np.where(~np.isnan(C[:,s]))[0]
        if len(i)<260: continue
        a=_mean(_tr1(H[i,s],L[i,s],C[i,s]),14); f=lambda n:_mean(C[i,s],n)
        x,y,z=pa(kind,O[i,s],H[i,s],L[i,s],C[i,s],np.nan_to_num(V[i,s]),a,f(50),f(200),f(20),WK[i],float(par)); e[i,s]=x>0; st[i,s]=y; g[i,s]=z
    return e,st,g
hi1=lambda:C>lg(H)
CARDS=[('pa01 fair value gap',1,0,2,40),('pa02 ICT 2022 model',2,0,2,40),('pa03 order block',3,0,2,40),('pa04 yesterday\'s low swept',4,0,'y',10),('pa05 last week\'s low swept',5,0,'g',10),('pa06 confirmed swing-low sweep',6,0,2,20),('pa07 turtle soup',7,0,2,10),('pa08 break of structure or change of character',8,0,2,40),('pa08 change of character only',8,1,2,40),
 ('pa09 discount half of the range',9,0,'g',40),('pa10 optimal trade entry 62-79%',10,.62,'g',40),('pa10 placebo 45-62%',10,.45,'g',40),('pa11 golden zone + turn-up ("89%")',11,0,'g',30),('pa11 placebo zone 45-55%',11,.45,'g',30),('pa12 golden zone, 1.272 goal',12,0,'g',60),('pa13 break and retest, 20 days',13,20,2,30),('pa13 break and retest, 50 days',13,50,2,30),('pa13 break and retest, 250 days',13,250,2,30),
 ('pa14 double bottom',14,0,'g',60),('pa15 inside day break',15,0,2,20),('pa16 NR7 bought',16,0,'y',10),('pa16 NR7 bought above the 200-day',16,1,'y',10),('pa17 NR7 break',17,0,2,10),('pa18 bullish engulfing at support',18,0,'g',20),('pa19 bearish engulfing bought, 5 days',19,0,'n',5),('pa20 hammer at support',20,0,'g',20),('pa21 false break of support',21,0,'g',20),('pa21 same, above the 200-day',21,1,'g',20),
 ('pa22 morning star',22,0,2,10),('pa22 morning star without the gap',22,1,2,10),('pa23 three white soldiers',23,0,2,10),('pa24 three-bar play',24,0,2,10),('pa25 support bounce, 2+ touches',25,0,2,20),('pa26 demand zone, first touch',26,0,2,40),('pa27 JeaFx structure zone',27,0,'g',60),('pa28 trendline break',28,0,2,40),('pa28 same, above the 200-day',28,1,2,40),('pa29 inverse head and shoulders',29,0,'g',60),
 ('pa30 ascending triangle',30,0,'g',60),('pa31 value area reclaim ("80% rule")',31,0,'g',20),('pa33 Al Brooks High 2',33,0,2,20),('pa34 breakout from a build-up',34,0,'20',60),('pa35 bullish harami',35,0,'y',10),('pa36 three outside down bought',36,0,'y',10),('pa37 outside day break',37,0,2,20)]
def rule(q):
    nm,k,p,x,mh=q; e,st,g=run(k,p); d=dict(ent=e,stop=st,mh=mh,order=False)
    if x==2: d['rr']=2.
    elif x=='g': d['goal']=g
    elif x=='y': d['ex']=hi1()
    elif x=='20': d['ex']=C<s_(20)
    return nm,d

if __name__=='__main__':
    import sys; a,b=int(sys.argv[2]),int(sys.argv[3])
    if sys.argv[1]=='table':
        if a==0: print(len(CARDS),'cards')
        for q in CARDS[a:b]:
            r=rule(q); import io,contextlib; f=io.StringIO()
            with contextlib.redirect_stdout(f): table([r])
            z=f.getvalue().split('\n'); print('\n'.join(z if q is CARDS[a] else z[1:]).rstrip('\n'),flush=True)
    else: R=[rule(q) for q in CARDS[a:b]]; accts([('LIVE RULE',LIVE_D)],n=12,rank=SC); accts(R,n=12,head=False)
