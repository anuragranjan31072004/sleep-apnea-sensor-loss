"""Equipment change (see device.py), second-version network. 400 evaluation patients, each predicted by the fold model that never saw them."""
import sys;sys.path.insert(0,"proj/src");import torch
_a=sys.argv;sys.argv=_a[:1]
from change import change
sys.argv=_a
from cvpred import *;from features import feats,G as FG;from sec import sec
if __name__=="__main__":
    torch.set_num_threads(int(os.environ.get("TH","2")));only=None if _a[1]=="all" else _a[1];ss=[int(x) for x in _a[2].split(",")];NN={k:nets([k],ss) for k in range(5)};S=json.load(open("proj/results/split.json"))["split"];ps,f=folds();fo=dict(zip(ps,f));R=[];t=time.time()
    for i,(sp,p) in enumerate([(sp,p) for sp in("calib","test") for p in S[sp]]):
        nm=p.split("/")[-1];ref=load(p);raw=change(np.load("proj/data/mgh/"+nm),[ord(c) for c in nm],only);F,V,y,sl,st=feats(raw);sc=st>=0;X=[]
        for g in FG: q=F[g].astype(np.float32);q[~V[g]]=np.nan;z=np.zeros((len(q),2*q.shape[1]),np.float32);X.append(np.concatenate([z,q,z,z[:,:q.shape[1]]],1))
        d=dict(X=np.concatenate(X,1)[sc]);x,na=tens(d,mu,sd);n=len(sc);l=(x,na,ref["y"].astype(np.float32),ref["sl"].astype(np.float32),sec(raw)[:n*30].reshape(n,30,NC)[sc],ref["ahi"],ref["id"],ref["tst"]);SC=[s for s in scen(len(x),l[6],5) if not s[0].startswith("P")]
        g=int(fo[p]);R+=rows(l,SC,NN[g],fold=g,role='test')+rows(l,SC,NN[(g-1)%5],fold=(g-1)%5,role='cal')
        if i%100==0:print(i,round(time.time()-t),flush=True)
    pd.DataFrame(R).to_parquet(f"proj/results/cvd_{_a[1]}.parquet");print("done",round(time.time()-t))
