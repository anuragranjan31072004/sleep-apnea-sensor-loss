"""Controlled equipment change: thermistor-like airflow, looser belts, slow oximeter. Defined once, before any result was seen.
Calibration patients play the role of the clinic's own unscored nights; test patients are its new patients."""
import sys;sys.path.insert(0,"proj/src")
import torch
from predict_gru import *; from features import feats,G as FG
# only: None = all three changes; or "flow", "belts", "oximeter"
def change(d,seed,only=None):
    r=np.random.default_rng(seed); d=dict(d); q=lambda x:np.sign(x)*np.sqrt(np.abs(x)); o={k:d[k] for k in("flow","chest","abd","spo2")}
    f=np.nan_to_num(d["flow"].astype(float)); s=np.median(np.abs(f-np.median(f)))+1e-9; d["flow"]=q((f-np.median(f))/s).astype(np.float32)
    for c in("chest","abd"):
        f=np.nan_to_num(d[c].astype(float)); f-=np.median(f); s=np.median(np.abs(f))+1e-9; d[c]=(np.sign(f)*np.abs(f/s)**.7+.3*r.standard_normal(len(f))).astype(np.float32)
    x=d["spo2"].astype(float); k=15; g=(x>50)&(x<=100.5); c=np.cumsum(np.r_[np.zeros(k),np.where(g,x,0)]); w=np.cumsum(np.r_[np.zeros(k),g]); y=(c[k:]-c[:-k])/np.maximum(w[k:]-w[:-k],1); d["spo2"]=np.where(g,np.round(y),x).astype(np.float32)
    if only is not None:
        for k in o:
            if k not in dict(flow=("flow",),belts=("chest","abd"),oximeter=("spo2",))[only]: d[k]=o[k]
    return d
def job(a):
    torch.set_num_threads(1); sp,p,only=a; nm=p.split("/")[-1]; ref=load(p)
    raw=change(np.load("proj/data/mgh/"+nm),[ord(c) for c in nm],only); F,V,y,sl,st=feats(raw); X=[]
    for g in FG:
        f=F[g].astype(np.float32); f[~V[g]]=np.nan; X.append(np.concatenate([np.zeros((len(f),2*f.shape[1]),np.float32),f,np.zeros((len(f),3*f.shape[1]),np.float32)],1))
    d=dict(X=np.concatenate(X,1)[st>=0]); X,na=tens(d,mu,sd); n=len(X); SC=[s for s in scen(n,nm) if not s[0].startswith("P") and (s[2] is None or s[2]<10)]
    XM=[masked(X,na,a) for _,a,_ in SC];x=torch.from_numpy(np.stack([q[0] for q in XM]));m=torch.from_numpy(np.stack([q[1] for q in XM]))
    with torch.no_grad(): o=[t(x,m) for t in NETS]
    e=np.mean([torch.nn.functional.softplus(q[...,0]).numpy()+1e-4 for q in o],0);s=np.mean([torch.sigmoid(q[...,1]).numpy() for q in o],0)
    return [dict(split=sp,id=ref["id"],ahi=ref["ahi"],tst=ref["tst"],trt=n/120,scen=sc,rep=k,e=float(ei.sum()),s=float(si.sum()/120),**{f"l{g}":float(1-a[:,g].mean()) for g in range(4)}) for (sc,a,k),ei,si in zip(SC,e,s)]
NETS=[]
for t in(1,2,3): n_=Net();n_.load_state_dict(torch.load(f"proj/models/gru_drop_{t}.pt"));n_.eval();NETS.append(n_)
if __name__=="__main__":
    from multiprocessing import get_context; import time
    only=sys.argv[1] if len(sys.argv)>1 else None; J=[(sp,p,only) for sp in("calib","test") for p in S[sp]]; t=time.time(); R=[]
    with get_context("spawn").Pool(2) as P:
        for i,r in enumerate(P.imap_unordered(job,J)):
            R+=r
            if i%200==0: print(i,round(time.time()-t),flush=True)
    pd.DataFrame(R).to_parquet("proj/results/nights_device"+("_"+only if only else "")+".parquet")
    print("done",round(time.time()-t))
