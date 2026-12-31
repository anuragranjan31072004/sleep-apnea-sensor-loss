import numpy as np,glob
from scipy import ndimage
G=["SpO2","Airflow","Effort","Cardiac"]; NF=[8,11,23,10]
MASKS=[tuple((i>>k)&1 for k in range(4)) for i in range(15,0,-1)]   # 1 = present
def name(m): return "+".join(g[0] for g,b in zip(G,m) if b)
def load(p):
    d=np.load(p); s=d["scored"]
    return dict(id=p.split("/")[-1][:-4],X=d["X"][s],y=d["y"][s]*d["sl"][s],ya=d["y"][s],sl=d["sl"][s],V=d["V"][s],ahi=float(d["ahi"]),tst=float(d["tst"]))
def apply(X,av):
    """av: (n,4) bool sensor availability per epoch. Any feature that would need a lost epoch becomes NaN."""
    X=X.copy(); n=len(X); c=0
    for g,f in enumerate(NF):
        a=av[:,g]
        if not a.all():
            p=np.r_[a[:1],a[:1],a,a[-1:],a[-1:]]
            for j,k in enumerate((0,1,2,3,4)):
                X[np.ix_(~p[k:k+n],range(c+j*f,c+(j+1)*f))]=np.nan
            r=ndimage.minimum_filter1d(a.astype(np.uint8),21,mode="nearest")>0
            X[np.ix_(~r,range(c+5*f,c+6*f))]=np.nan
        c+=6*f
    return X
def whole(n,m): return np.tile(np.array(m,bool),(n,1))
def rand_loss(n,rng,p=.5):
    """each sensor fails with prob p at a uniform time and stays off; at least one sensor never fails"""
    a=np.ones((n,4),bool); f=rng.random(4)<p
    if f.all(): f[rng.integers(4)]=False
    for g in np.where(f)[0]: a[int(rng.random()*n):,g]=False
    return a
def sev(a): return np.digitize(a,[5,15,30])
