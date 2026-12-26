"""Reads the maths of the Vibe-Trading ranking formulas (as text) and works it out with my own building blocks. Nothing from the repo is imported or run:
only the operations listed here are understood, everything else is refused and the formula is skipped."""
import ast,glob,os,warnings; import numpy as np, pandas as pd; from numba import njit
warnings.filterwarnings('ignore'); ROOT='/home/user/hkuds/vibe-trading/agent/src/factors/zoo/'
class No(Exception): pass
D=pd.DataFrame
def like(a,x): return D(a,index=x.index,columns=x.columns)
def clean(x): return x.replace([np.inf,-np.inf],np.nan)
@njit(cache=True)
def _tsr(X,n):
    T,S=X.shape; r=np.full((T,S),np.nan)
    for s in range(S):
        for t in range(n-1,T):
            x=X[t,s]; a=b=0; ok=True
            for j in range(t-n+1,t+1):
                y=X[j,s]
                if np.isnan(y): ok=False; break
                a+=y<x; b+=y==x
            if ok: r[t,s]=(a+.5*(b+1))/n
    return r
@njit(cache=True)
def _arg(X,n,sg):
    T,S=X.shape; r=np.full((T,S),np.nan)
    for s in range(S):
        for t in range(n-1,T):
            k=0; best=-np.inf; ok=True
            for j in range(n):
                y=sg*X[t-n+1+j,s]
                if np.isnan(y): ok=False; break
                if y>=best: best=y; k=j                      # ties: the most recent day
            if ok: r[t,s]=k
    return r
@njit(cache=True)
def _wma(X,w):
    n=len(w); T,S=X.shape; r=np.full((T,S),np.nan)
    for s in range(S):
        for t in range(n-1,T):
            a=0.
            for j in range(n): a+=X[t-n+1+j,s]*w[j]
            r[t,s]=a
    return r
@njit(cache=True)
def _prod(X,n):
    T,S=X.shape; r=np.full((T,S),np.nan)
    for s in range(S):
        for t in range(n-1,T):
            a=1.
            for j in range(n): a*=X[t-n+1+j,s]
            r[t,s]=a
    return r
def A(x): return x.to_numpy(float)
def I_(n):
    n=int(n)
    if n<1: raise No('window')
    return n
def lag(x,n=1,**k):
    if int(n)<1: raise No('looks ahead')                      # a negative shift would read the future
    return x.shift(int(n))
def safe_div(a,b,eps=1e-12): return clean(a.astype(float)/(b.astype(float)+eps*np.sign(b.astype(float))).where(b!=0))
def zs(x): sd=x.std(axis=1); return clean(x.sub(x.mean(axis=1),axis=0).div(sd.where(sd>0),axis=0))
def mean_(x,n): return x.rolling(I_(n),min_periods=I_(n)).mean()
def ts_slope(x,n): w=np.arange(n)-(n-1)/2; return like(_wma(A(x),w/(w@w)),x)
def spow(x,p): return clean(np.sign(x)*np.abs(x)**p)
def obs(*q):
    r=None
    for f,n in q: s=f.notna().astype(float).rolling(n,min_periods=n).min()==1; r=s if r is None else r&s
    return r
def tern(c,a,b): 
    f=lambda z:A(z) if isinstance(z,D) else float(z)
    return clean(like(np.where(c.to_numpy(bool),f(a),f(b)),c))
def dw(n): w=np.arange(1,n+1,dtype=float); return w/w.sum()
OPS=dict(rank=lambda x:x.rank(axis=1,pct=True),zscore=zs,scale=lambda x,a=1.:x.mul(a).div(x.abs().sum(axis=1).where(lambda z:z>0),axis=0),ts_rank=lambda x,n:like(_tsr(A(x),I_(n)),x),
 ts_corr=lambda x,y,n:clean(x.astype(float).rolling(I_(n),min_periods=I_(n)).corr(y.astype(float))),ts_cov=lambda x,y,n:clean(x.astype(float).rolling(I_(n),min_periods=I_(n)).cov(y.astype(float))),ts_mean=mean_,
 ts_std=lambda x,n:x.rolling(I_(n),min_periods=I_(n)).std(),ts_slope=ts_slope,ts_resi=lambda x,n:x-(mean_(x,n)+ts_slope(x,n)*((n-1)/2)),ts_max=lambda x,n:x.rolling(I_(n),min_periods=I_(n)).max(),ts_min=lambda x,n:x.rolling(I_(n),min_periods=I_(n)).min(),
 ts_argmax=lambda x,n:like(_arg(A(x),I_(n),1.),x),ts_argmin=lambda x,n:like(_arg(A(x),I_(n),-1.),x),delta=lambda x,d:x-lag(x,d),decay_linear=lambda x,n:like(_wma(A(x),dw(I_(n))),x),signed_power=spow,observed_over=obs,safe_div=safe_div,
 vwap=lambda p,market=None:p['vwap'],geometric_wma=lambda x,n:like(_wma(A(x),(lambda w:w/w.sum())(.9**np.arange(n-1,-1,-1.))),x),ind_neutralize=lambda x,p:x.sub(x.mean(axis=1),axis=0),where_ternary=tern,
 rolling_sum=lambda x,n:x.rolling(I_(n),min_periods=I_(n)).sum(),delay=lag,make_one=lambda x:like(np.ones(x.shape),x),rolling_prod=lambda x,n:like(_prod(A(x),I_(n)),x),benchmark_close=lambda p:p['bench'],float=float,int=int,len=len,abs=np.abs,min=min,max=max)
NP={k:getattr(np,k) for k in 'maximum minimum where log sign abs fmax fmin log1p power isfinite sqrt ceil broadcast_to arange ones_like tile full exp'.split()}; CONST=dict(nan=np.nan,inf=np.inf,float64=np.float64,newaxis=None,e=np.e)
META={'shift','rolling','where','sum','notna','to_numpy','abs','mean','astype','ewm','clip','isna','copy','pow','replace','mask','div','mul','sub','add','skew','min','max','std','fillna','cumprod','quantile','pct_change','reshape','corr','cov','var','median','kurt'}
class Fn:
    def __init__(s,n,env): s.n=n; s.env=env
    def __call__(s,*a,**k):
        e=dict(s.env); ar=s.n.args; names=[x.arg for x in ar.args]; dv=ar.defaults
        for nm,d in zip(names[len(names)-len(dv):],dv): e[nm]=ev(d,s.env)
        e.update(zip(names,a)); e.update(k)
        return ev(s.n.body,e) if isinstance(s.n,ast.Lambda) else body(s.n.body,e)
def body(b,e):
    for x in b:
        if isinstance(x,ast.Expr) and isinstance(x.value,ast.Constant): continue
        if isinstance(x,ast.Return): return ev(x.value,e)
        if isinstance(x,ast.FunctionDef): e[x.name]=Fn(x,e); continue
        if isinstance(x,ast.AnnAssign) and x.value is not None and isinstance(x.target,ast.Name): e[x.target.id]=ev(x.value,e); continue
        if isinstance(x,ast.Assign) and len(x.targets)==1:
            t=x.targets[0]; v=ev(x.value,e)
            if isinstance(t,ast.Name): e[t.id]=v; continue
            if isinstance(t,ast.Tuple) and all(isinstance(q,ast.Name) for q in t.elts):
                for q,w in zip(t.elts,v): e[q.id]=w
                continue
        raise No(type(x).__name__)
import operator as op
BO={ast.Add:op.add,ast.Sub:op.sub,ast.Mult:op.mul,ast.Div:op.truediv,ast.Pow:op.pow,ast.BitAnd:op.and_,ast.BitOr:op.or_,ast.FloorDiv:op.floordiv}; CO={ast.Lt:op.lt,ast.Gt:op.gt,ast.LtE:op.le,ast.GtE:op.ge,ast.Eq:op.eq,ast.NotEq:op.ne}; UO={ast.USub:op.neg,ast.Invert:op.invert,ast.UAdd:op.pos}
def ev(x,e):
    if isinstance(x,ast.Constant): return x.value
    if isinstance(x,ast.Name):
        if x.id in e: return e[x.id]
        if x.id in OPS: return OPS[x.id]
        if x.id in('bool',): return bool
        raise No('name '+x.id)
    if isinstance(x,ast.BinOp) and type(x.op) in BO: return BO[type(x.op)](ev(x.left,e),ev(x.right,e))
    if isinstance(x,ast.UnaryOp) and type(x.op) in UO: return UO[type(x.op)](ev(x.operand,e))
    if isinstance(x,ast.Compare) and len(x.ops)==1 and type(x.ops[0]) in CO: return CO[type(x.ops[0])](ev(x.left,e),ev(x.comparators[0],e))
    if isinstance(x,(ast.Tuple,ast.List)): return tuple(ev(q,e) for q in x.elts) if isinstance(x,ast.Tuple) else [ev(q,e) for q in x.elts]
    if isinstance(x,ast.Lambda): return Fn(x,dict(e))
    if isinstance(x,ast.Slice): return slice(*[None if q is None else ev(q,e) for q in(x.lower,x.upper,x.step)])
    if isinstance(x,ast.Subscript): return ev(x.value,e)[ev(x.slice,e)]
    if isinstance(x,ast.Attribute):
        if isinstance(x.value,ast.Name) and x.value.id=='np':
            if x.attr in NP: return NP[x.attr]
            if x.attr in CONST: return CONST[x.attr]
            raise No('np.'+x.attr)
        v=ev(x.value,e)
        if x.attr in('index','columns','shape') and isinstance(v,(D,np.ndarray)): return getattr(v,x.attr)
        raise No('.'+x.attr)
    if isinstance(x,ast.Call):
        a=[ev(q,e) for q in x.args]; k={q.arg:ev(q.value,e) for q in x.keywords}; f=x.func
        if isinstance(f,ast.Name): 
            g=ev(f,e)
            if not(isinstance(g,Fn) or f.id in OPS): raise No('call '+f.id)
            return g(*a,**k)
        if isinstance(f,ast.Attribute):
            if isinstance(f.value,ast.Name) and f.value.id=='np': return ev(f,e)(*a,**k)
            if isinstance(f.value,ast.Name) and f.value.id=='pd':
                if f.attr=='DataFrame': return D(*a,**k)
                raise No('pd.'+f.attr)
            v=ev(f.value,e)
            if f.attr not in META or not isinstance(v,(D,pd.Series,np.ndarray)) and type(v).__module__.split('.')[0]!='pandas': raise No('.'+f.attr)
            if f.attr=='shift': return lag(v,*a,**k)
            if f.attr=='pct_change': n=a[0] if a else k.get('periods',1); return v/lag(v,n)-1
            if f.attr=='rolling' and k.get('center'): raise No('centred window')
            if f.attr=='fillna' and k.get('method'): raise No('fill')
            return getattr(v,f.attr)(*a,**k)
    raise No(type(x).__name__)
FILES=[(z+'/'+os.path.basename(f)[:-3],f) for z in('academic','alpha101','gtja191','qlib158') for f in sorted(glob.glob(ROOT+z+'/*.py')) if not f.endswith('__init__.py')]
def formula(f,P):
    t=ast.parse(open(f).read()); e={}; fn=None
    for x in t.body:
        if isinstance(x,ast.FunctionDef):
            if x.name=='compute': fn=x
            else: e[x.name]=Fn(x,e)
        elif isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and not x.targets[0].id.startswith('__'):
            try: e[x.targets[0].id]=ev(x.value,e)
            except No: pass
    r=Fn(fn,e)(P)
    if not isinstance(r,D): raise No('result')
    return clean(r.astype(float))
def panel(O,H,L,C,V):
    f=lambda x:D(np.asarray(x,float)); p=dict(open=f(O),high=f(H),low=f(L),close=f(C),volume=f(V)); p['vwap']=(p['open']+p['high']+p['low']+p['close'])/4; p['amount']=p['vwap']*p['volume']
    p['bench']=D(np.repeat(np.nanmean(np.asarray(C,float),1)[:,None],C.shape[1],1)); return p
