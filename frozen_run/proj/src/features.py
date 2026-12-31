"""Per-epoch (30 s) features for four sensor groups. Every group is computed only from its own signal,
so masking a group removes all information that sensor carried."""
import numpy as np,os,sys,glob
from scipy import signal,ndimage,fft
EP=30
AH={"hypopnea","obstructiveapnea","centralapnea","mixedapnea"}
def ep(x,f,n): return x[:n*EP*f].reshape(n,EP*f)
def runmax(b):
    """longest run of True per row, in samples"""
    r=np.zeros(len(b)); c=np.zeros(len(b))
    for j in range(b.shape[1]):
        c=(c+1)*b[:,j]; r=np.maximum(r,c)
    return r
def breath(x,m):
    """1-Hz breathing amplitude normalised by a 5-min local baseline"""
    sos=signal.butter(2,[.12,.7],btype="band",fs=8,output="sos")
    x=np.nan_to_num(x); f=signal.sosfiltfilt(sos,x)
    e=np.abs(signal.hilbert(f,fft.next_fast_len(len(f)))[:len(f)]); e=e[:m*8].reshape(m,8).mean(1)
    e=ndimage.uniform_filter1d(e,3); b=ndimage.percentile_filter(e,70,size=301)
    glob_=np.median(b)+1e-12
    return e/np.maximum(b,.05*glob_),b/glob_,f[:m*8]
def ampfeat(e,b,n):
    E=ep(e,1,n); 
    return np.c_[E.min(1),E.mean(1),np.percentile(E,25,axis=1),E.std(1),E.max(1),(E<.2).mean(1),(E<.5).mean(1),(E<.7).mean(1),runmax(E<.25),runmax(E<.6),ep(b,1,n).mean(1)]
AN=["min","mean","p25","sd","max","f20","f50","f70","run25","run60","base"]
def flat(x,f,n):
    X=ep(x,f,n); return X.std(1)
def feats(d):
    m=int(d["dur"]); n=m//EP; m=n*EP
    F={};V={}
    # oximetry
    s=d["spo2"][:m].astype(float); bad=(s<50)|(s>100.5); bad|=np.abs(np.r_[0,np.diff(s)])>4
    ok=ep(~bad,1,n).mean(1)>=.5; s2=np.where(bad,np.nan,s); g=np.where(~bad)[0]
    if len(g)>600:
        si=np.interp(np.arange(m),g,s2[g]); b=ndimage.percentile_filter(si,90,size=181); dr=b-si
        on=np.r_[False,(dr[1:]>=3)&(dr[:-1]<3)]; S=ep(si,1,n);D=ep(dr,1,n)
        F["spo2"]=np.c_[S.min(1),S.mean(1),S.std(1),D.max(1),D.mean(1),ep(on,1,n).sum(1),(S<90).mean(1),S[:,-1]-S[:,0]]
    else: F["spo2"]=np.zeros((n,8)); ok[:]=False
    V["spo2"]=ok
    # airflow
    e,b,f=breath(d["flow"],m); F["flow"]=ampfeat(e,b,n); sd=flat(f,8,n); V["flow"]=(sd>.02*np.median(sd)) & (np.median(sd)>1e-6)
    # effort belts
    ec,bc,fc=breath(d["chest"],m); ea,ba,fa=breath(d["abd"],m)
    C=ep(fc,8,n);A=ep(fa,8,n); r=((C-C.mean(1,keepdims=True))*(A-A.mean(1,keepdims=True))).mean(1)/(C.std(1)*A.std(1)+1e-9)
    F["effort"]=np.c_[ampfeat(ec,bc,n),ampfeat(ea,ba,n),r]
    sc,sa=flat(fc,8,n),flat(fa,8,n); V["effort"]=((sc>.02*np.median(sc))&(np.median(sc)>1e-6))|((sa>.02*np.median(sa))&(np.median(sa)>1e-6))
    # cardiac
    h=d["hr"][:2*m].astype(float); a=d["ramp"][:2*m].astype(float); nb=np.isnan(h)
    ok=ep(~nb,2,n).mean(1)>=.5; g=np.where(~nb)[0]
    if len(g)>1200:
        t=np.arange(2*m); h=np.interp(t,g,h[g]); a=np.interp(t,g,a[g]); md=ndimage.percentile_filter(h[::2],50,size=301).repeat(2)
        dh=h-md; an=a/ (ndimage.uniform_filter1d(a,601)+1e-9)
        sos=signal.butter(2,[.012,.05],btype="band",fs=2,output="sos"); cy=np.abs(signal.sosfiltfilt(sos,dh)); hf=np.abs(signal.sosfiltfilt(signal.butter(2,[.12,.5],btype="band",fs=2,output="sos"),an))
        H=ep(dh,2,n)
        F["cardiac"]=np.c_[H.mean(1),H.std(1),H.max(1),H.min(1),H.max(1)-H.min(1),ep(cy,2,n).mean(1),ep(hf,2,n).mean(1),ep(hf,2,n).std(1),ep(an,2,n).std(1),md[::2*EP][:n]/np.median(h)]
    else: F["cardiac"]=np.zeros((n,10)); ok[:]=False
    V["cardiac"]=ok
    # targets
    st=d["stage"][:n]; ev=d["ev_t"];k=d["ev_k"]
    keep=np.array([(x in AH) or x.startswith("HYP") or x.startswith("APNEA") for x in k],bool) if len(k) else np.zeros(0,bool)
    mid=(ev[keep,0]+ev[keep,1])/2 if len(k) else np.zeros(0); i=(mid//EP).astype(int); i=i[(i>=0)&(i<n)]
    y=np.bincount(i,minlength=n).astype(np.float32); sl=(st>0)
    return F,V,y,sl,st
G=["spo2","flow","effort","cardiac"]
def run(p):
    try:
        d=dict(np.load(p)); F,V,y,sl,st=feats(d); X=[];own=[]
        for gi,g in enumerate(G):
            f=F[g].astype(np.float32); f[~V[g]]=np.nan; n=len(f)
            pad=np.full((4,f.shape[1]),np.nan,np.float32); P=np.r_[pad,f,pad]
            L=[P[4+k:4+k+n] for k in (-2,-1,0,1,2)]
            c=np.r_[np.zeros((1,f.shape[1])),np.cumsum(np.nan_to_num(f),0)]; w=np.r_[np.zeros((1,f.shape[1])),np.cumsum(~np.isnan(f),0)]
            lo=np.clip(np.arange(n)-10,0,n);hi=np.clip(np.arange(n)+11,0,n); q=(c[hi]-c[lo])/np.maximum(w[hi]-w[lo],1); q[(w[hi]-w[lo])<1]=np.nan
            Z=np.concatenate(L+[q.astype(np.float32)],1); X.append(Z); own+= [gi]*Z.shape[1]
        X=np.concatenate(X,1)
        tst=(sl).sum()*EP/3600; ev=y[sl].sum(); evall=y.sum()
        o=p.replace("/data/","/feat/"); os.makedirs(os.path.dirname(o),exist_ok=True)
        np.savez(o,X=X,own=np.array(own),y=y,sl=sl,scored=(st>=0),V=np.stack([V[g] for g in G],1),tst=tst,ahi=ev/max(tst,1e-6),nsleep=ev,nall=evall)
        return p,"ok"
    except Exception as e: return p,repr(e)
if __name__=="__main__":
    from multiprocessing import Pool
    ps=sorted(glob.glob(sys.argv[1]))
    ps=[p for p in ps if not os.path.exists(p.replace("/data/","/feat/"))]
    with Pool(2) as P:
        for p,r in P.imap_unordered(run,ps):
            if r!="ok": print(p,r)
    print("done",len(ps))
