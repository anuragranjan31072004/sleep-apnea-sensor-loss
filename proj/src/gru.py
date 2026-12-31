"""Mask-aware bidirectional GRU over the whole night. usage: gru.py SEED MODE(drop|full)"""
import numpy as np,json,sys,time,torch,torch.nn as nn,os
sys.path.insert(0,"proj/src"); from common import *
torch.set_num_threads(2)
own=np.repeat(np.arange(4),[6*f for f in NF]); off=np.r_[0,np.cumsum([6*f for f in NF])]
CUR=np.concatenate([np.arange(off[g]+2*NF[g],off[g]+3*NF[g]) for g in range(4)]); OWN=np.repeat(np.arange(4),NF)   # current-epoch features only; the GRU supplies context
class Net(nn.Module):
    def __init__(s,h=96):
        super().__init__(); s.e=nn.Sequential(nn.Linear(len(CUR)+4,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,h),nn.GELU())
        s.g=nn.GRU(h,h,2,batch_first=True,bidirectional=True,dropout=.2); s.o=nn.Sequential(nn.Dropout(.2),nn.Linear(2*h,2))
    def forward(s,x,m):
        h=s.e(torch.cat([x,m],-1)); h,_=s.g(h); return s.o(h)
def tens(d,mu,sd):
    if mu is None:
        X=d["X"][:,CUR].astype(np.float32);nat=~np.isnan(X);X=np.where(nat,np.clip(X,-9e3,9e8),-9999.).astype(np.float32);return X,np.stack([nat[:,OWN==g].any(1) for g in range(4)],1)
    X=(d["X"][:,CUR]-mu)/sd; nat=~np.isnan(X); X=np.clip(np.nan_to_num(X),-6,6).astype(np.float32)
    na=np.stack([nat[:,OWN==g].any(1) for g in range(4)],1)
    return X,na
def masked(X,na,av):
    a=(av&na); return X*a[:,OWN],a.astype(np.float32)
def batch(L,avs):
    n=max(len(l[0]) for l in L); B=len(L); X=np.zeros((B,n,len(CUR)),np.float32);M=np.zeros((B,n,4),np.float32);Y=np.zeros((B,n),np.float32);S=np.zeros((B,n),np.float32);W=np.zeros((B,n),np.float32)
    for i,(l,av) in enumerate(zip(L,avs)):
        k=len(l[0]); X[i,:k],M[i,:k]=masked(l[0],l[1],av); Y[i,:k]=l[2];S[i,:k]=l[3];W[i,:k]=1
    return map(torch.from_numpy,(X,M,Y,S,W))
def loss(o,Y,S,W):
    lam=torch.nn.functional.softplus(o[...,0])+1e-4
    return ((lam-Y*torch.log(lam))*W).sum()/W.sum()+.3*(torch.nn.functional.binary_cross_entropy_with_logits(o[...,1],S,reduction="none")*W).sum()/W.sum()
if __name__=="__main__":
    seed=int(sys.argv[1]); mode=sys.argv[2]; tag=f"gru_{mode}_{seed}"; torch.manual_seed(seed); r=np.random.default_rng(seed)
    S=json.load(open("proj/results/split.json"))["split"]
    T=[load(p) for p in S["train"]];U=[load(p) for p in S["tune"]]
    A=np.concatenate([d["X"][::7,CUR] for d in T]); mu=np.nanmedian(A,0); sd=np.nanpercentile(A,84,axis=0)-np.nanpercentile(A,16,axis=0); sd=np.where(sd<1e-3,np.nanstd(A,0)+1e-3,sd/2); np.savez("proj/models/gru_norm.npz",mu=mu,sd=sd)
    P=lambda L:[(*tens(d,mu,sd),d["y"].astype(np.float32),d["sl"].astype(np.float32)) for d in L]
    T=P(T);U=P(U)
    def draw(n,r):
        if mode=="full": return np.ones((n,4),bool)
        u=r.random(); return np.ones((n,4),bool) if u<.25 else whole(n,MASKS[r.integers(15)]) if u<.7 else rand_loss(n,r)
    rv=np.random.default_rng(99); UA=[[np.ones((len(u[0]),4),bool) if k==0 or mode=="full" else (whole(len(u[0]),MASKS[rv.integers(15)]) if k%2 else rand_loss(len(u[0]),rv)) for u in U] for k in range(1 if mode=="full" else 5)]
    net=Net(); E=30; B=12; st=len(T)//B; opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=1e-2); sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=E*st,pct_start=.15); best=9;bad=0;t0=time.time()
    for ep in range(E):
        net.train(); o=r.permutation(len(T)); o=sorted(o[:st*B],key=lambda i:len(T[i][0])+r.random()*150); bs=[o[i*B:(i+1)*B] for i in range(st)]; r.shuffle(bs)
        for b in bs:
            X,M,Y,Z,W=batch([T[i] for i in b],[draw(len(T[i][0]),r) for i in b]); l=loss(net(X,M),Y,Z,W); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
        net.eval(); v=[]
        with torch.no_grad():
            for av in UA:
                for i in range(0,len(U),16): X,M,Y,Z,W=batch(U[i:i+16],av[i:i+16]); v.append((float(loss(net(X,M),Y,Z,W)),float(W.sum())))
        v=np.array(v); v=(v[:,0]*v[:,1]).sum()/v[:,1].sum()
        if v<best: best=v;bad=0;torch.save(net.state_dict(),f"proj/models/{tag}.pt")
        else: bad+=1
        print(tag,ep,"%.4f"%v,"best %.4f"%best,round(time.time()-t0),flush=True)
        if bad>=12: break
