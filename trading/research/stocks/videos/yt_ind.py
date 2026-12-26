"""Indicators the YouTube videos use, on daily bars, one column per stock (each stock on its own trading days, nothing from the future)."""
import sys,os; sys.path.insert(0,'/home/user/content-agent/trading/research/stocks')
from id_feat import *
from data import clean,BARS
from dt import rsi as _rsi
import pickle
IDX=[np.where(~np.isnan(C[:,s]))[0] for s in range(S)]
def _vol():
    p=os.path.join(os.path.dirname(BARS),'vol.npy')
    if os.path.exists(p): return np.load(p)
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): raw,_=clean(pickle.load(open(BARS,'rb')))
    V=np.full((T,S),np.nan,np.float32); ix={str(d):i for i,d in enumerate(dates)}
    for j,s in enumerate(syms):
        for d,b in raw[str(s)].items():
            if d in ix: V[ix[d],j]=b[4]
    np.save(p,V); return V
V=_vol().astype(float)
def per(f,k=1,first=0):
    """f(o,h,l,c,v) for each stock on its own bars. The first `first` bars stay empty (warm-up)."""
    out=[np.full((T,S),np.nan) for _ in range(k)]
    for s in range(S):
        i=IDX[s]
        if len(i)<max(first+5,30): continue
        r=f(O[i,s],H[i,s],L[i,s],C[i,s],np.nan_to_num(V[i,s])); r=(r,) if k==1 else r
        for q in range(k): x=np.asarray(r[q],float).copy(); x[:first]=np.nan; out[q][i,s]=x
    return out[0] if k==1 else out
@njit(cache=True)
def _ema(x,n):
    r=np.empty(len(x)); a=2/(n+1); r[0]=x[0]
    for i in range(1,len(x)): r[i]=a*x[i]+(1-a)*r[i-1]
    return r
@njit(cache=True)
def _rma(x,n):
    r=np.empty(len(x)); r[0]=x[0]
    for i in range(1,len(x)): r[i]=r[i-1]+(x[i]-r[i-1])/n
    return r
def _sma(x,n):
    r=np.full(len(x),np.nan); k=np.where(~np.isnan(x))[0]                      # a warm-up gap at the start stays empty
    if len(k)==0: return r
    y=x[k[0]:]
    if len(y)>=n: c=np.cumsum(np.r_[0,y]); r[k[0]+n-1:]=(c[n:]-c[:-n])/n
    return r
@njit(cache=True)
def _mm(x,n,mx):
    r=np.full(len(x),np.nan)
    for i in range(n-1,len(x)):
        w=x[i-n+1:i+1]; r[i]=w.max() if mx else w.min()
    return r
_hi=lambda x,n:_mm(x,n,True); _lo=lambda x,n:_mm(x,n,False)
def _tr(h,l,c): p=np.r_[c[0],c[:-1]]; return np.maximum(h-l,np.maximum(abs(h-p),abs(l-p)))
_atr=lambda h,l,c,n:_rma(_tr(h,l,c),n)
def _lag(x,n=1): r=np.full(len(x),np.nan); r[n:]=x[:-n]; return r
@njit(cache=True)
def _super(h,l,c,a,k):
    n=len(c); d=np.ones(n); st=np.empty(n); mid=(h+l)/2; ub=mid+k*a; lb=mid-k*a; st[0]=lb[0]
    for i in range(1,n):
        if not (ub[i]<ub[i-1] or c[i-1]>ub[i-1]): ub[i]=ub[i-1]
        if not (lb[i]>lb[i-1] or c[i-1]<lb[i-1]): lb[i]=lb[i-1]
        d[i]=(-1 if c[i]<lb[i] else 1) if d[i-1]>0 else (1 if c[i]>ub[i] else -1)
        st[i]=lb[i] if d[i]>0 else ub[i]
    return d,st
@njit(cache=True)
def _psar(h,l,af0,step,mx):
    n=len(h); d=np.ones(n); sar=np.empty(n); sar[0]=l[0]; ep=h[0]; af=af0
    for i in range(1,n):
        x=sar[i-1]+af*(ep-sar[i-1])
        if d[i-1]>0:
            x=min(x,l[i-1],l[max(i-2,0)])
            if l[i]<x: d[i]=-1; x=ep; ep=l[i]; af=af0
            else:
                d[i]=1
                if h[i]>ep: ep=h[i]; af=min(af+step,mx)
        else:
            x=max(x,h[i-1],h[max(i-2,0)])
            if h[i]>x: d[i]=1; x=ep; ep=h[i]; af=af0
            else:
                d[i]=-1
                if l[i]<ep: ep=l[i]; af=min(af+step,mx)
        sar[i]=x
    return d,sar
@njit(cache=True)
def _ut(c,a,k):
    n=len(c); ts=np.empty(n); ts[0]=c[0]; pos=np.zeros(n)
    for i in range(1,n):
        q=k*a[i]; p=ts[i-1]
        ts[i]=max(p,c[i]-q) if (c[i]>p and c[i-1]>p) else min(p,c[i]+q) if (c[i]<p and c[i-1]<p) else (c[i]-q if c[i]>p else c[i]+q)
        pos[i]=1 if (c[i-1]<p and c[i]>p) else -1 if (c[i-1]>p and c[i]<p) else pos[i-1]
    return pos
@njit(cache=True)
def _chand(h,l,c,a,n,k):
    N=len(c); d=np.ones(N); ls=np.empty(N); ss=np.empty(N)
    for i in range(N):
        j=max(0,i-n+1); x=c[j:i+1].max()-k*a[i]; y=c[j:i+1].min()+k*a[i]
        if i>0:
            if c[i-1]>ls[i-1]: x=max(x,ls[i-1])
            if c[i-1]<ss[i-1]: y=min(y,ss[i-1])
            d[i]=1 if c[i]>ss[i-1] else -1 if c[i]<ls[i-1] else d[i-1]
        ls[i]=x; ss[i]=y
    return d
_memo={}
_CD=os.path.join(os.path.dirname(BARS),'ytcache'); os.makedirs(_CD,exist_ok=True)
def _keep(f,x):                                      # written beside and then moved, so two runs at once never read half a file
    q=f'{f}.{os.getpid()}.npy'; np.save(q,x); os.replace(q,f)
def I(name,*p):
    """Indicator matrix by name and settings, kept in memory and on disk once made."""
    k=(name,)+p
    if k in _memo: return _memo[k]
    f=os.path.join(_CD,'_'.join(map(str,k))+'.npy')
    if os.path.exists(f): _memo[k]=np.load(f); return _memo[k]
    r=_make(name,*p)
    for q in [k]+[z for z in _memo if not os.path.exists(os.path.join(_CD,'_'.join(map(str,z))+'.npy'))]: _keep(os.path.join(_CD,'_'.join(map(str,q))+'.npy'),_memo[q])
    return r
def _make(name,*p):
    k=(name,)+p
    z=1e-12
    if name=='ema': r=per(lambda o,h,l,c,v:_ema(c,p[0]),first=p[0])
    elif name=='sma': r=per(lambda o,h,l,c,v:_sma(c,p[0]))
    elif name=='rsi': r=per(lambda o,h,l,c,v:_rsi(c,p[0]),first=p[0]*5 if p[0]>5 else 20)
    elif name=='atr': r=per(lambda o,h,l,c,v:_atr(h,l,c,p[0]),first=p[0]*3)
    elif name=='hh': r=per(lambda o,h,l,c,v:_hi(h,p[0]))
    elif name=='ll': r=per(lambda o,h,l,c,v:_lo(l,p[0]))
    elif name=='hc': r=per(lambda o,h,l,c,v:_hi(c,p[0]))
    elif name=='lc': r=per(lambda o,h,l,c,v:_lo(c,p[0]))
    elif name=='vsma': r=per(lambda o,h,l,c,v:_sma(v,p[0]))
    elif name in ('macd','macds'):
        a,b,g_=p or (12,26,9); mm=per(lambda o,h,l,c,v:(lambda q:(q,_ema(q,g_)))(_ema(c,a)-_ema(c,b)),2,first=b+g_); _memo[('macd',)+p]=mm[0]; _memo[('macds',)+p]=mm[1]; return _memo[k]
    elif name in ('stk','std'):
        n,a,b=p; mm=per(lambda o,h,l,c,v:(lambda q:(q,_sma(q,b)))(_sma(100*(c-_lo(l,n))/(np.maximum(_hi(h,n)-_lo(l,n),z)),a) if n<=len(c) else c*np.nan),2); _memo[('stk',)+p]=mm[0]; _memo[('std',)+p]=mm[1]; return _memo[k]
    elif name in ('srk','srd'):
        n,q_,a,b=p
        def f(o,h,l,c,v): x=_rsi(c,n); x=np.nan_to_num(x,nan=50.); q=100*(x-_lo(x,q_))/np.maximum(_hi(x,q_)-_lo(x,q_),z); u=_sma(np.nan_to_num(q,nan=50.),a); return u,_sma(np.nan_to_num(u,nan=50.),b)
        mm=per(f,2,first=n*4); _memo[('srk',)+p]=mm[0]; _memo[('srd',)+p]=mm[1]; return _memo[k]
    elif name in ('st','stl'):
        n,kk=p; mm=per(lambda o,h,l,c,v:_super(h,l,c,_atr(h,l,c,n),kk),2,first=n*3); _memo[('st',)+p]=mm[0]; _memo[('stl',)+p]=mm[1]; return _memo[k]
    elif name in ('ps','psl'):
        mm=per(lambda o,h,l,c,v:_psar(h,l,.02,.02,.2),2,first=30); _memo[('ps',)]=mm[0]; _memo[('psl',)]=mm[1]; return _memo[k]
    elif name=='ut': r=per(lambda o,h,l,c,v:_ut(c,_atr(h,l,c,p[1]),p[0]),first=30)
    elif name=='chand': r=per(lambda o,h,l,c,v:_chand(h,l,c,_atr(h,l,c,p[0]),*p),first=p[0]*2)
    elif name in ('bbm','bbs'):
        mm=per(lambda o,h,l,c,v:(lambda q:(q,np.sqrt(np.clip(_sma(c*c,p[0])-q*q,z,None))))(_sma(c,p[0])),2); _memo[('bbm',)+p]=mm[0]; _memo[('bbs',)+p]=mm[1]; return _memo[k]
    elif name in ('pdi','mdi','adxx'):
        def f(o,h,l,c,v):
            u,d=np.diff(h,prepend=h[0]),-np.diff(l,prepend=l[0]); a=_atr(h,l,c,p[0]); x=100*_rma(np.where((u>d)&(u>0),u,0.),p[0])/np.maximum(a,z); y=100*_rma(np.where((d>u)&(d>0),d,0.),p[0])/np.maximum(a,z); return x,y,_rma(100*abs(x-y)/np.maximum(x+y,z),p[0])
        mm=per(f,3,first=p[0]*3); _memo[('pdi',)+p],_memo[('mdi',)+p],_memo[('adxx',)+p]=mm; return _memo[k]
    elif name in ('tenkan','kijun','spana','spanb'):      # the cloud as drawn under today's bar (made 26 bars ago)
        def f(o,h,l,c,v): t=(_hi(h,9)+_lo(l,9))/2; j=(_hi(h,26)+_lo(l,26))/2; return t,j,_lag((t+j)/2,26),_lag((_hi(h,52)+_lo(l,52))/2,26)
        mm=per(f,4); _memo[('tenkan',)],_memo[('kijun',)],_memo[('spana',)],_memo[('spanb',)]=mm; return _memo[k]
    elif name in ('hao','hac','hah','hal'):
        def f(o,h,l,c,v):
            hc=(o+h+l+c)/4; ho=np.empty(len(c)); ho[0]=(o[0]+c[0])/2
            for i in range(1,len(c)): ho[i]=(ho[i-1]+hc[i-1])/2
            return ho,hc,np.maximum(h,np.maximum(ho,hc)),np.minimum(l,np.minimum(ho,hc))
        mm=per(f,4,first=10); _memo[('hao',)],_memo[('hac',)],_memo[('hah',)],_memo[('hal',)]=mm; return _memo[k]
    elif name in ('vip','vim'):
        def f(o,h,l,c,v): t=_sma(_tr(h,l,c),p[0]); return _sma(np.r_[0,abs(h[1:]-l[:-1])],p[0])/t,_sma(np.r_[0,abs(l[1:]-h[:-1])],p[0])/t
        mm=per(f,2,first=p[0]+1); _memo[('vip',)+p],_memo[('vim',)+p]=mm; return _memo[k]
    elif name=='wpr': r=per(lambda o,h,l,c,v:-100*(_hi(h,p[0])-c)/np.maximum(_hi(h,p[0])-_lo(l,p[0]),z))
    elif name=='cci':
        def f(o,h,l,c,v): x=(h+l+c)/3; q=_sma(x,p[0]); w=np.lib.stride_tricks.sliding_window_view(x,p[0]); d=np.full(len(c),np.nan); d[p[0]-1:]=abs(w-w.mean(1,keepdims=True)).mean(1); return (x-q)/np.maximum(.015*d,z)
        r=per(f)
    elif name=='ao': r=per(lambda o,h,l,c,v:_sma((h+l)/2,5)-_sma((h+l)/2,34))
    elif name=='obv': r=per(lambda o,h,l,c,v:np.cumsum(np.sign(np.diff(c,prepend=c[0]))*v))
    elif name=='obve': r=per(lambda o,h,l,c,v:_ema(np.cumsum(np.sign(np.diff(c,prepend=c[0]))*v),p[0]),first=p[0]*2)
    elif name=='cmf': r=per(lambda o,h,l,c,v:_sma(np.where(h>l,((c-l)-(h-c))/np.maximum(h-l,z),0)*v,p[0])/np.maximum(_sma(v,p[0]),z))
    elif name=='sqm':
        def f(o,h,l,c,v):
            n=p[0]; x=c-((_hi(h,n)+_lo(l,n))/2+_sma(c,n))/2; r_=np.full(len(c),np.nan); q=np.arange(n)-(n-1)/2; w=np.lib.stride_tricks.sliding_window_view(np.nan_to_num(x),n); b=(w*q).sum(1)/(q*q).sum(); r_[n-1:]=w.mean(1)+b*(n-1)/2; return r_
        r=per(f,first=p[0]*2)
    elif name=='down': r=per(lambda o,h,l,c,v:_run(c))                # closes down in a row
    elif name=='rngmin': r=per(lambda o,h,l,c,v:_lo(h-l,p[0]))
    else: raise KeyError(name)
    _memo[k]=r; return r
@njit(cache=True)
def _run(c):
    r=np.zeros(len(c))
    for i in range(1,len(c)): r[i]=r[i-1]+1 if c[i]<c[i-1] else 0
    return r
@njit(cache=True)
def _lagm(C,X,n):
    """value n of the stock's own bars earlier"""
    r=np.full(X.shape,np.nan)
    for s in range(C.shape[1]):
        q=np.empty(n,np.int64); m=0
        for t in range(C.shape[0]):
            if np.isnan(C[t,s]): continue
            if m>=n: r[t,s]=X[q[m%n],s]
            q[m%n]=t; m+=1
    return r
def lg(x,n=1): return _lagm(C,np.asarray(x,float),n)
def xup(a,b): return (a>b)&(lg(a)<=lg(b) if not np.isscalar(b) else lg(a)<=b)
def xdn(a,b): return (a<b)&(lg(a)>=lg(b) if not np.isscalar(b) else lg(a)>=b)
def new(x): return x&(lg(x)==0)
def within(x,n):
    r=x.copy(); y=x.astype(float)
    for i in range(1,n): r|=lg(y,i)==1
    return r
if __name__=='__main__':
    i=IDX[list(map(str,syms)).index('AAPL')][-3:]; j=list(map(str,syms)).index('AAPL')
    for q in (('ema',200),('rsi',14),('atr',14),('macd',),('macds',),('stk',14,3,3),('std',14,3,3),('srk',14,14,3,3),('st',10,3.),('stl',10,3.),('ps',),('psl',),('bbm',20),('bbs',20),('pdi',14),('mdi',14),('adxx',14),('tenkan',),('spana',),('spanb',),('hac',),('vip',14),('wpr',14),('cci',20),('ao',),('cmf',20),('sqm',20),('chand',22,3.),('ut',1.,10),('down',)): print(q,np.round(I(*q)[i,j],3))
    print('volume check',V[i,j],'pool size on the last day',int(E[-1].sum()))
