"""Learning test: a model learns from all past trades which setups win, is refitted each New Year on earlier trades only, and scores the next year.
Run: python3 id_learn.py build, then fit (needs scikit-learn), then account."""
import sys,warnings; warnings.filterwarnings('ignore')
import numpy as np
import os; stage=sys.argv[1]; OUT=os.environ.get('LEARN_DIR','/tmp/claude-0/s/472803025735/scratchpad/bt/ideas/learn/')
if stage=='build':      # every passing stock as a trade, with everything known at the close of the signal day
    from id_feat import *
    E=allev(); t=E[:,0].astype(int); s=E[:,1].astype(int); V,V3=vix()
    pas=~np.isnan(SC); br=pas.sum(1); low=np.nanmean(np.where(np.isfinite(m['rsi2']),m['rsi2']<30,np.nan),1); abv=np.nanmean(np.where(np.isfinite(m['d200']),m['d200']>0,np.nan),1)
    F=dict(score=SC,rsi2=m['rsi2'],ibs=m['ibs'],ret1=m['ret1'],ret5=m['ret5'],ret5v=m['ret5v'],mom1=m['mom1'],mom6=m['mom6'],mom12=m['mom12'],hi52=m['hi52'],d200=m['d200'],d50=m['d50'],vol20=m['vol20'],rvol=m['rvol'],adx=m['adx'],mhist=m['mhist'],macd=m['macd'],
      z20=m['z20'],mfi=m['mfi'],rsi14=m['rsi14'],stoch=m['stoch'],fib60=m['fib60'],res5=RES5,resz=RESZ,rel5=REL5,beta=BETA,news5=anyin(NEWSDAY,5).astype(float),gap3=anyin(GAPDN,3).astype(float),
      spy200=col(SPYD['d200']),spy50=col(SPYD['d50']),spyrsi=col(SPYD['rsi2']),spyvol=col(SPYD['vol20']),vix=col(V),vixrel=col(V/V3),npass=col(br.astype(float)),dipshare=col(low),above200=col(abv))
    X=np.column_stack([np.asarray(f,float)[t,s] for f in F.values()]); np.savez(OUT+'ev.npz',X=X.astype(np.float32),names=np.array(list(F)),E=E,mon=MON[t],day=np.array([str(d)[:10] for d in dates])[t]); print(X.shape,'missing %.4f'%np.isnan(X).mean())
if stage=='fit':
    from sklearn.ensemble import HistGradientBoostingClassifier as HC,HistGradientBoostingRegressor as HR
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    z=np.load(OUT+'ev.npz'); X,E,day=z['X'].astype(float),z['E'],z['day']; y=np.clip(E[:,2],-.15,.15); w=(E[:,2]>0).astype(int); yr=np.array([int(d[:4]) for d in day]); X=np.clip(X,np.nanpercentile(X[yr<2012],.5,axis=0),np.nanpercentile(X[yr<2012],99.5,axis=0))
    P={k:np.full(len(y),np.nan) for k in ('gbwin','gbret','lrwin','lrret')}; Q={k:np.full(len(y),np.nan) for k in P}      # Q: where the score sits among the training trades
    for Y in range(2012,2027):
        tr=(day<f'{Y-1}-11-25'); te=yr==Y
        pp=dict(max_depth=3,learning_rate=.04,max_iter=150,min_samples_leaf=300,l2_regularization=5,random_state=1)
        M={'gbwin':HC(**pp),'gbret':HR(**pp),'lrwin':make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(C=.01)),'lrret':make_pipeline(SimpleImputer(),StandardScaler(),Ridge(3000))}
        for k,mo in M.items():
            mo.fit(X[tr],w[tr] if 'win' in k else y[tr]); f=(lambda A:mo.predict_proba(A)[:,1]) if 'win' in k else mo.predict; a=np.sort(f(X[tr])); P[k][te]=f(X[te]); Q[k][te]=np.searchsorted(a,P[k][te])/len(a)
    np.savez(OUT+'pred.npz',E=E,**{k:v for k,v in P.items()},**{'q_'+k:v for k,v in Q.items()})
    print('how well the scores sort unseen trades: results by fifth, worst to best predicted'); 
    for lo,hi in ((2012,2017),(2018,2026)):
        i=(yr>=lo)&(yr<=hi); print(lo,hi,'trades',i.sum(),'all: avg %+.2f%% win %.1f%%'%(E[i,2].mean()*100,w[i].mean()*100))
        for k in P:
            q=np.quantile(P[k][i],[.2,.4,.6,.8]); g=np.searchsorted(q,P[k][i]); print(f'  {k:6s} AUC {roc_auc_score(w[i],P[k][i]):.3f}  avg',' '.join(f'{E[i,2][g==j].mean()*100:+5.2f}' for j in range(5)),'  win',' '.join(f'{w[i][g==j].mean()*100:4.0f}' for j in range(5)))
if stage=='account':      # does it help the account? Skip its worst picks, or let it choose the order
    from id_feat import *
    z=np.load(OUT+'pred.npz'); E=z['E']; t,s=E[:,0].astype(int),E[:,1].astype(int); mat=lambda k:(lambda A:(A.__setitem__((t,s),z[k]),A)[1])(np.full((T,S),np.nan)); V=[('live',{})]
    for k,n in (('gbret','trees, profit'),('gbwin','trees, win chance'),('lrret','linear, profit')):
        q=mat('q_'+k); p=mat(k)
        for c in (.2,.4): V.append((f'{n}: skip its worst {c*100:.0f}%',dict(cand=cands(np.where(q>c,SC,np.nan)))))
        V.append((f'{n}: it picks the order',dict(cand=cands(np.where(np.isnan(SC),np.nan,p)))))
    bench(V,n=40,periods=(('2012-01-03','2017-12-29'),P2))
    VX=vix()[0][t]; yr=np.array([int(str(d)[:4]) for d in dates])[t]; p=z['gbret']; print('\ntrees (profit), 2018-26: best against worst half inside each VIX range (avg %, win %)')
    for lo,hi in ((0,15),(15,20),(20,30),(30,99)):
        i=(yr>=2018)&(VX>=lo)&(VX<hi); a=p[i]>=np.median(p[i]); y=E[i,2]*100; print(f'  VIX {lo}-{hi}: {i.sum():5d} trades  best {y[a].mean():+.2f} {np.mean(y[a]>0)*100:.0f}%   worst {y[~a].mean():+.2f} {np.mean(y[~a]>0)*100:.0f}%')
