import pickle, json, numpy as np
r=pickle.load(open('/tmp/claude-0/s/472803025735/scratchpad/bt/stk/full/raw.pkl','rb')); pool=json.load(open('/home/user/content-agent/trading/stock_pool.json'))['symbols']
out=[]
for s in pool:
    if s not in r: continue
    k=[d for d in sorted(r[s]) if '2025-11-20'<=str(d)[:10]<'2026-02-23']
    if len(k)<55: continue
    out.append((float(np.median([r[s][d][3]*r[s][d][4] for d in k])),s))
out.sort(reverse=True); print(len(out)); L=[s for _,s in out[:59]]
for i in range(0,59,20): print(json.dumps((['SPY'] if i==0 else [])+L[i:i+20-(i==0)] if i==0 else L[i-1:i+19]))
print([(s,round(v/1e6)) for v,s in out[55:62]])
