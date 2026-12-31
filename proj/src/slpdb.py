"""MIT-BIH Polysomnographic Database: 18 nights recorded with whatever sensors were attached (11 without oximetry). Only 30-s apnea labels exist,
so event detection is tested, not the AHI. usage: slpdb.py extract | test SEEDS"""
import sys;sys.path.insert(0,"proj/src");import numpy as np,os,glob
if sys.argv[1]=="extract":
    from extract import *;from features import feats,G;from sec import sec;import wfdb,warnings;warnings.filterwarnings("ignore")
    P=B+"slpdb/1.0.0/";os.makedirs("proj/feat/slp",exist_ok=True);os.makedirs("proj/sec/slp",exist_ok=True);t=tempfile.mkdtemp()
    for r in get(P+"RECORDS").decode().split():
        for e in("hea","dat","st"): open(f"{t}/{r}.{e}","wb").write(get(P+f"{r}.{e}"))
        q=wfdb.rdrecord(f"{t}/{r}");x=np.nan_to_num(q.p_signal);n=q.sig_name;m=len(x)//250;d=dict(dur=m);c={k:next((x[:,i] for i,s in enumerate(n) if w(s)),None) for k,w in dict(ecg=lambda s:s=="ECG",flow=lambda s:"nasal" in s,chest=lambda s:"chest" in s or "sum" in s,abd=lambda s:"abdom" in s,spo2=lambda s:s=="SO2").items()}
        z=np.zeros(8*m,np.float32);dn=lambda y:signal.resample_poly(y-np.median(y),4,125).astype(np.float32)[:8*m] if y is not None else z
        d["flow"]=dn(c["flow"]);b1=c["chest"] if c["chest"] is not None else c["abd"];b2=c["abd"] if c["abd"] is not None else c["chest"];d["chest"],d["abd"]=dn(b1),dn(b2)
        for k in("flow","chest","abd"): d[k]=np.r_[d[k],np.zeros(max(0,8*m-len(d[k])),np.float32)]
        d["spo2"]=np.median(c["spo2"][:m*250].reshape(m,250),1).astype(np.float32) if c["spo2"] is not None else np.zeros(m,np.float32);d["hr"],d["ramp"]=hr_from_ecg(c["ecg"],250,2*m)
        a=wfdb.rdann(f"{t}/{r}","st");st=np.full(m//30,-1);y=np.zeros(m//30)
        for s,u in zip(a.sample,a.aux_note):
            u=u.strip("\x00").split();i=int(round(s/250/30))
            if u and i<len(st): st[i]=0 if u[0] in("W","MT") else 1;y[i]=any(k in("H","HA","OA","X","CA","CAA") for k in u[1:])
        d["stage"]=st;d["ev_t"]=np.zeros((0,2));d["ev_k"]=[];F,V,_,sl,s_=feats(d);X=[]
        for g in G:
            f=F[g].astype(np.float32);f[~V[g]]=np.nan;w=np.full((len(f),2*f.shape[1]),np.nan,np.float32);X.append(np.concatenate([w,f,w,w[:,:f.shape[1]]],1))
        np.savez(f"proj/feat/slp/{r}.npz",X=np.concatenate(X,1),y=y.astype(np.float32),sl=sl,scored=st>=0,V=np.stack([V[g] for g in G],1),tst=max(sl.sum()/120,.01),ahi=0.);np.save(f"proj/sec/slp/{r}.npy",sec(d));print(r,{g:round(V[g].mean(),2) for g in G},"spo2 med",np.median(d["spo2"]),"event epochs in sleep",round((y*sl).sum()/max(sl.sum(),1),2))
else:
    ss=[int(x) for x in sys.argv[2].split(",")];sys.argv=["x"];from cvpred import *;from sklearn.metrics import roc_auc_score;N=nets(range(5),ss);R=[]
    for p in sorted(glob.glob("proj/feat/slp/*.npz")):
        l=night(p,mu,sd);X,M,Z,*_=bat([l],[np.ones((len(l[0]),4),bool)])
        with torch.no_grad(): e=np.mean([nn.functional.softplus(t(X,M,Z)[0,:,0]).numpy() for t in N],0)
        s=l[3]>0;y=l[2][s]>0;R.append((l[6],l[1].mean(0)>.3,y,e[s]))
        if 0<y.sum()<len(y):print(l[6],"".join(c for c,b in zip("SAEC",R[-1][1]) if b),len(y),round(y.mean(),2),"AUC",round(roc_auc_score(y,e[s]),3))
    for nm,f in(("with SpO2",lambda v:v[0]),("without SpO2",lambda v:not v[0]),("all",lambda v:True)):
        q=[r for r in R if f(r[1])];w=[(roc_auc_score(r[2],r[3]),len(r[2])) for r in q if 0<r[2].sum()<len(r[2])];print(nm,"nights",len(q),"pooled AUC",round(roc_auc_score(np.concatenate([r[2] for r in q]),np.concatenate([r[3] for r in q])),3),"mean per night",round(np.mean([a for a,_ in w]),3))
