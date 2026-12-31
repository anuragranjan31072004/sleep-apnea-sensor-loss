import numpy as np
from scipy import ndimage,signal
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
