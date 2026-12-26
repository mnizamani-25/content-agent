"""How strict should the dip test be? The live screener asks for RSI(2) under 30 and ranks by momentum + dip + MACD. Same ranking, looser gates. python3 yt_dip.py [reruns] [cost multiple]"""
from yt_core import *
import strat,sys
n=int(sys.argv[1]) if len(sys.argv)>1 else 40; cx=float(sys.argv[2]) if len(sys.argv)>2 else 1.
FR=next(v for k,v in strat._c.items() if k[0]==100)[2]['mix mom1 dip0.5 vol0 macd0.5 fib0'].astype(float); UP=E&(m['mom12']>0)&(m['adx']>20); r2=m['rsi2']
def gate(x,rank=None): return cands(np.where(UP&x,FR if rank is None else rank,nan))
if __name__=='__main__':
    V_=[('live rule: RSI2 under 30',{})]+[(f'RSI2 under {k}',dict(cand=gate(r2<k))) for k in (10,20,40,50,60,70,80,90)]+[('no dip test',dict(cand=gate(np.ones((T,S),bool))))]
    if cx!=1: V_=[(k,dict(v,cost=cx)) for k,v in V_]
    bench(V_,n=n)
