"""Night-level sums for every split, method and sensor-loss scenario. usage: predict.py tune,calib | test,ucd"""
import numpy as np,json,sys,os,glob,lightgbm as lgb,time
from multiprocessing import Pool
sys.path.insert(0,"proj/src"); from common import *
S=json.load(open("proj/results/split.json"))["split"]; S["ucd"]=sorted(glob.glob("proj/feat/ucd/*.npz"))
own=np.repeat(np.arange(4),[6*f for f in NF]); med=np.load("proj/models/median.npy"); M={}
def mdl(t):
    if t not in M: M[t]=[lgb.Booster(model_file=f"proj/models/{t}_{k}.txt") for k in("ev","sl")]
    return M[t]
def pr(t,X):
    e,s=mdl(t); return e.predict(X,num_threads=1),s.predict(X,num_threads=1)
KR=8
def dedicated(a):
    i,(split,p)=a; d=load(p); n=len(d["y"]); X=d["X"]; rows=[]
    for m in MASKS[1:]:
        e,s=pr("ded_"+"".join(map(str,m)),X[:,np.isin(own,np.where(m)[0])]); av=whole(n,m)
        rows.append(dict(split=split,id=d["id"],ahi=d["ahi"],tst=d["tst"],trt=n/120,meth="ded",scen="W:"+name(m),e=float(e.sum()),s=float(s.sum()/120),n=n/120,**{f"l{g}":float(1-m[g]) for g in range(4)}))
    return rows,None
def night(a):
    i,(split,p)=a; d=load(p); n=len(d["y"]); X=d["X"]; rows=[]; rng=np.random.default_rng([ord(c) for c in os.path.basename(p)])
    base=dict(split=split,id=d["id"],ahi=d["ahi"],tst=d["tst"],trt=n/120)
    def add(meth,scen,av,Xi,keep=None,**k):
        e,s=pr(meth if meth in("full","drop") or meth.startswith("ded") else "full",Xi)
        if keep is not None: e,s=e[keep],s[keep]
        rows.append({**base,"meth":meth,"scen":scen,"e":float(e.sum()),"s":float(s.sum()/120),"n":len(e)/120,**{f"l{g}":float(1-av[:,g].mean()) for g in range(4)},**k})
        return e,s
    ep={}
    for m in MASKS:
        av=whole(n,m); Xi=apply(X,av); nm=name(m); T="W:"+nm
        e,s=add("drop",T,av,Xi); ep[nm]=e
        add("full",T,av,Xi)
        Xm=np.where(np.repeat([~np.isin(own,np.where(m)[0])],n,0),med,X); add("impute",T,av,Xm)
    f0,s0=pr("full",X); f0,s0=np.r_[0,np.cumsum(f0)],np.r_[0,np.cumsum(s0)]
    def valid(scen,av,**k):
        """clinical shortcut: keep only the part of the night in which every sensor worked"""
        c=int(av.all(1).sum())-10
        if c>=120: rows.append({**base,"meth":"validonly","scen":scen,"e":float(f0[c]),"s":float(s0[c]/120),"n":c/120,**{f"l{h}":float(1-av[:,h].mean()) for h in range(4)},**k})
    for g in range(4):
        for t in (.25,.5,.75):
            av=np.ones((n,4),bool); av[int(t*n):,g]=False; T=f"P:{G[g][0]}:{t}"; add("drop",T,av,apply(X,av)); valid(T,av)
    for r in range(KR):
        av=rand_loss(n,rng); add("drop","R",av,apply(X,av),rep=r); valid("R",av,rep=r)
    return rows,dict(split=split,id=d["id"],y=d["y"].astype(np.uint8),sl=d["sl"],**{"e_"+k:v.astype(np.float32) for k,v in ep.items()})
if __name__=="__main__":
    import pandas as pd,pickle
    t=time.time(); sp=sys.argv[1].split(","); J=[(s,p) for s in sp for p in S[s]]
    ded=len(sys.argv)>2; F=dedicated if ded else night; tag="ded_" if ded else ""
    with Pool(2) as P: O=P.map(F,list(enumerate(J)),chunksize=4)
    pd.DataFrame([r for o in O for r in o[0]]).to_parquet(f"proj/results/nights_{tag}{'_'.join(sp)}.parquet"); ded or pickle.dump([o[1] for o in O],open(f"proj/results/epochs_{'_'.join(sp)}.pkl","wb"))
    print("done",len(J),round(time.time()-t))
