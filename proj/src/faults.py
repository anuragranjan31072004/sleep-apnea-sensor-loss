"""Sensors that are present but wrong. Faults are added to the raw signals of 200 patients; a small quality detector (trained on development patients) decides per epoch whether a sensor can be trusted.
usage: faults.py train ; faults.py test"""
import sys;sys.path.insert(0,"proj/src");a_=sys.argv;sys.argv=["x"];from cvpred import *;from features import feats,G as FG;from sec import sec;from scipy import ndimage;import lightgbm as lgb,pickle
FT={"oximeter stuck":0,"oximeter motion artefact":0,"oximeter slow averaging":0,"airflow cannula displaced":1,"airflow flat":1,"airflow saturated":1,"belts loose":2,"ECG contact noise":3}
def fault(d,name,r):
    d={k:np.array(v) for k,v in d.items()};m=int(d["dur"]);t0=int(m*r.uniform(.2,.7));s=d["spo2"].astype(float)
    if name=="oximeter stuck": s[t0:]=np.median(s[max(t0-30,0):t0+1])
    elif name=="oximeter motion artefact":
        t=t0
        while t<len(s): t+=int(r.exponential(240))+10;L=int(r.uniform(5,25));s[t:t+L]-=r.uniform(4,20)
        s=np.clip(s,55,100)
    elif name=="oximeter slow averaging": s[t0:]=np.round(ndimage.uniform_filter1d(s,21)[t0:])
    d["spo2"]=s.astype(np.float32);T=8*t0
    if name.startswith("airflow"):
        x=d["flow"].astype(float);sc=np.median(np.abs(x-np.median(x)))+1e-9;n=len(x)-T
        if n>0:
            if name.endswith("flat"): x[T:]=np.median(x)+.01*sc*r.standard_normal(n)
            elif name.endswith("displaced"): x[T:]=np.median(x)+(x[T:]-np.median(x))*np.maximum(np.exp(-np.arange(n)/4800),.08)+.05*sc*r.standard_normal(n)
            else: x[T:]=np.clip(x[T:]-np.median(x),-.7*sc,.7*sc)+np.median(x)
        d["flow"]=x.astype(np.float32)
    if name=="belts loose":
        for k in("chest","abd"): x=d[k].astype(float);c=np.median(x);sc=np.median(np.abs(x-c))+1e-9;x[T:]=c+(x[T:]-c)*.04+.05*sc*r.standard_normal(max(len(x)-T,0));d[k]=x.astype(np.float32)
    if name=="ECG contact noise":
        h=d["hr"].astype(float);q=2*t0;n=len(h)-q;h[q:]=np.clip(75+ndimage.gaussian_filter1d(r.standard_normal(n),2)*60,35,170);d["hr"]=h.astype(np.float32);p=d["ramp"].astype(float);p[q:]=np.nanmedian(p)*np.exp(.6*r.standard_normal(n));d["ramp"]=p.astype(np.float32)
    return d,t0//30
def ql(d,n):
    """quality features per epoch, one block per sensor, from that sensor's raw signal alone"""
    w=lambda x,f:ndimage.uniform_filter1d(x,f);o={}
    s=d["spo2"][:n*30].astype(float);df=np.abs(np.r_[0,np.diff(s)]);E=lambda x,k:x[:n*k].reshape(n,k)
    ctx=lambda v:np.c_[v,w(v,11),ndimage.maximum_filter1d(v,11),ndimage.minimum_filter1d(v,11)]
    o[0]=np.concatenate([ctx(v) for v in(E(s,30).std(1),(E(df,30)<.05).mean(1),E(df,30).max(1),(E(df,30)>=3).sum(1),np.median(E(s,30),1),E(s,30).min(1),E(np.abs(np.r_[0,0,np.diff(s,2)]),30).mean(1))],1)
    def br(x):
        x=x[:n*240].astype(float);x=x-np.median(x);X=E(x,240);sd=X.std(1);g=np.percentile(sd,70)+1e-9;hf=np.diff(X,axis=1).std(1)/(sd+1e-9);mx=np.abs(X).max(1);cl_=(np.abs(X)>.97*mx[:,None]).mean(1);return np.concatenate([ctx(v) for v in(np.log(sd/g+1e-4),hf,cl_,mx/(sd+1e-9))],1)
    o[1]=br(d["flow"]);o[2]=np.c_[br(d["chest"]),br(d["abd"])]
    h=d["hr"][:n*60].astype(float);p=d["ramp"][:n*60].astype(float);na=E(np.isnan(h).astype(float),60).mean(1);h=np.nan_to_num(h,nan=np.nanmedian(h) if (~np.isnan(h)).any() else 70);p=np.nan_to_num(p,nan=np.nanmedian(p) if (~np.isnan(p)).any() else 1);p=p/(np.median(p)+1e-9)
    o[3]=np.concatenate([ctx(v) for v in(na,E(np.abs(np.r_[0,np.diff(h)]),60).mean(1),E(h,60).std(1),E(np.abs(np.r_[0,np.diff(p)]),60).mean(1),E(p,60).std(1))],1);return o
def rng(nm,f): return np.random.default_rng([ord(c) for c in nm+f])
def packed(raw,ref):
    F,V,y,sl,st=feats(raw);sc=st>=0;X=[]
    for g in FG: q=F[g].astype(np.float32);q[~V[g]]=np.nan;z=np.zeros((len(q),2*q.shape[1]),np.float32);X.append(np.concatenate([z,q,z,z[:,:q.shape[1]]],1))
    x,na=tens(dict(X=np.concatenate(X,1)[sc]),mu,sd);n=len(sc);return (x,na,ref["y"].astype(np.float32),ref["sl"].astype(np.float32),sec(raw)[:n*30].reshape(n,30,NC)[sc],ref["ahi"],ref["id"],ref["tst"]),sc
if __name__=="__main__":
    torch.set_num_threads(1);S=json.load(open("proj/results/split.json"))["split"];ps,f=folds();fo=dict(zip(ps,f));t=time.time()
    if a_[1]=="train":
        X={g:[] for g in range(4)};Y={g:[] for g in range(4)};P={g:[] for g in range(4)}
        for i,p in enumerate((S["train"]+S["tune"])[::4]):
            nm=p.split("/")[-1];d=dict(np.load("proj/data/mgh/"+nm));n=int(d["dur"])//30;q=ql(d,n)
            for g in range(4):X[g].append(q[g]);Y[g].append(np.zeros(n));P[g].append(np.full(n,i))
            for k,g in FT.items():
                if k=="oximeter slow averaging":continue          # kept out of training: an unseen kind of fault
                z,e=fault(d,k,rng(nm,k));q=ql(z,n);X[g].append(q[g][e:]);Y[g].append(np.ones(n-e));P[g].append(np.full(n-e,i))
        M={}
        for g in range(4):
            x,y,p=np.concatenate(X[g]),np.concatenate(Y[g]),np.concatenate(P[g]);tr=p%3!=0;mdl=lgb.train(dict(objective="binary",learning_rate=.08,num_leaves=31,verbosity=-1,num_threads=1,seed=1,min_child_samples=100),lgb.Dataset(x[tr],y[tr]),150);v=mdl.predict(x[~tr]);th=np.quantile(v[y[~tr]==0],.995);M[g]=(mdl.model_to_string(),th);print("sensor",g,"validation patients",len(set(p[~tr])),"threshold %.3f"%th,"found %.3f"%(v[y[~tr]==1]>th).mean(),flush=True)
        pickle.dump(M,open("proj/models/quality.pkl","wb"));print(round(time.time()-t))
    else:
        M={g:(lgb.Booster(model_str=s),th) for g,(s,th) in pickle.load(open("proj/models/quality.pkl","rb")).items()};NN={k:nets([k],[1,2]) for k in range(5)};R=[];U=S["test"]
        for i,p in enumerate(U):
            nm=p.split("/")[-1];ref=load(p);d=dict(np.load("proj/data/mgh/"+nm))
            for k in[None,*FT]:
                z,e=(d,10**9) if k is None else fault(d,k,rng(nm,k));l,sc=packed(z,ref);n=len(sc);q=ql(z,n);bad=np.stack([ndimage.median_filter((M[g][0].predict(q[g])>M[g][1]).astype(np.uint8),21)>0 for g in range(4)],1);tr=np.zeros((n,4),bool)
                if k: tr[e:,FT[k]]=True
                m=len(l[0]);SC=[("as is",np.ones((m,4),bool),0),("detector",~bad[sc],0)]+([("known",~tr[sc],0)] if k else [])
                for r in rows(l,SC,NN[int(fo[p])],fold=int(fo[p])): r["fault"]=k or "none";r["hit"]=float(bad[tr].mean()) if tr.any() else np.nan;r["false"]=float(bad[~tr].mean());r["badlen"]=float(tr[sc].mean());R.append(r)
            if i%20==0:print(i,round(time.time()-t),flush=True)
        pd.DataFrame(R).to_parquet("proj/results/v4/faults.parquet");print("done",round(time.time()-t))
