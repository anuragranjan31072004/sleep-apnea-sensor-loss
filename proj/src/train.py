"""Train the models. Split is by patient: train / 94 tune / 200 calibrate / 200 test, after quality control."""
import numpy as np,glob,json,os,sys,time,lightgbm as lgb
sys.path.insert(0,"proj/src"); from common import *
ps=sorted(glob.glob("proj/feat/mgh/*.npz")); meta=[]
for p in ps:
    d=np.load(p); meta.append((p,float(d["ahi"]),float(d["tst"]),d["scored"].sum()*30/3600,*(d["V"][d["scored"]].mean(0) if d["scored"].any() else [0]*4)))
ok=[m for m in meta if m[2]>=3 and m[3]>=4]; print("nights",len(meta),"kept",len(ok))
rng=np.random.default_rng(2027); a=np.array([m[1] for m in ok]); o=np.argsort(a+1e-9*rng.random(len(a)))
# patients ordered by AHI and dealt out evenly, so every split has the same severity mix
lab=np.empty(len(ok),"U5"); n=len(ok); nt,nv,nc=200,94,200
want=np.array(["test"]*nt+["calib"]*nc+["tune"]*nv+["train"]*(n-nt-nc-nv))
pos=np.argsort(np.concatenate([(np.arange(k)+rng.random(k))/k for k in (nt,nc,nv,n-nt-nc-nv)])); lab[o]=want[pos]
S={s:[ok[i][0] for i in np.where(lab==s)[0]] for s in("train","tune","calib","test")}
json.dump(dict(split=S,meta=[list(map(lambda x:x if isinstance(x,str) else float(x),m)) for m in meta]),open("proj/results/split.json","w"))
for s in S: v=np.array([ok[i][1] for i in np.where(lab==s)[0]]); print(s,len(v),"AHI med %.1f"%np.median(v),np.bincount(sev(v),minlength=4))
T=[load(p) for p in S["train"]]; U=[load(p) for p in S["tune"]]
def stack(L,mode,seed):
    r=np.random.default_rng(seed); X=[];
    for d in L:
        n=len(d["y"])
        if mode=="full": X.append(d["X"])
        elif mode=="drop": X.append(apply(d["X"],whole(n,MASKS[r.integers(15)]) if r.random()<.6 else rand_loss(n,r)))
        else: X.append(apply(d["X"],whole(n,mode)))
    return np.concatenate(X)
y=np.concatenate([d["y"] for d in T]); s=np.concatenate([d["sl"] for d in T]).astype(int)
yu=np.concatenate([d["y"] for d in U]); su=np.concatenate([d["sl"] for d in U]).astype(int); print("epochs",len(y),"event epochs %.3f"%(y>0).mean(),"sleep %.3f"%s.mean(),flush=True)
P=dict(learning_rate=.06,num_leaves=63,min_data_in_leaf=200,feature_fraction=.4,bagging_fraction=.7,bagging_freq=1,lambda_l2=5,max_bin=63,num_threads=2,verbosity=-1,seed=1)
os.makedirs("proj/models",exist_ok=True)
def fit(tag,X,yy,ss,Xu,yyu,ssu):
    for t,obj,a,b in(("ev","poisson",yy,yyu),("sl","binary",ss,ssu)):
        f=f"proj/models/{tag}_{t}.txt"
        if os.path.exists(f): continue
        t0=time.time(); d=lgb.Dataset(X,a,free_raw_data=True); e=lgb.Dataset(Xu,b,reference=d)
        m=lgb.train({**P,"objective":obj},d,1200,valid_sets=[e],callbacks=[lgb.early_stopping(40,verbose=False)])
        m.save_model(f); print(tag,t,m.best_iteration,"%.4f"%list(m.best_score["valid_0"].values())[0],round(time.time()-t0),"s",flush=True)
Xf=stack(T,"full",0); Xuf=stack(U,"full",0)
fit("full",Xf,y,s,Xuf,yu,su)
Xd=np.concatenate([Xf,stack(T,"drop",1)]); Xud=np.concatenate([Xuf,stack(U,"drop",2)]); 
np.save("proj/models/median.npy",np.nanmedian(Xf[::20],0)); 
fit("drop",Xd,np.r_[y,y],np.r_[s,s],Xud,np.r_[yu,yu],np.r_[su,su]); del Xd,Xud
own=np.repeat(np.arange(4),[6*f for f in NF])
for m in MASKS[1:]:
    c=np.isin(own,np.where(np.array(m))[0]); fit("ded_"+"".join(map(str,m)),Xf[:,c],y,s,Xuf[:,c],yu,su)
