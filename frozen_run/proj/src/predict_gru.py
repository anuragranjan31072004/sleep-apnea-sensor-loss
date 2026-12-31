"""Same scenarios as predict.py, for the recurrent network. usage: predict_gru.py splits tags"""
import pandas as pd,torch,sys; sys.path.insert(0,"proj/src"); from gru import *; from predict import S
Z=np.load("proj/models/gru_norm.npz"); mu,sd=Z["mu"],Z["sd"]; KR=20
def scen(n,name_):
    r=np.random.default_rng([ord(c) for c in name_]); o=[("W:"+name(m),whole(n,m),None) for m in MASKS]
    for g in range(4):
        for t in (.25,.5,.75):
            a=np.ones((n,4),bool); a[int(t*n):,g]=False; o.append((f"P:{G[g][0]}:{t}",a,None))
    return o+[("R",rand_loss(n,r),k) for k in range(KR)]
if __name__=="__main__":
    torch.set_num_threads(2); rows=[]; ep=[]
    nets={}
    for t in sys.argv[2].split(","): nets[t]=Net(); nets[t].load_state_dict(torch.load(f"proj/models/gru_{t}.pt")); nets[t].eval()
    for sp in sys.argv[1].split(","):
        for p in S[sp]:
            d=load(p); X,na=tens(d,mu,sd); n=len(X); SC=scen(n,p.split("/")[-1]); XM=[masked(X,na,a) for _,a,_ in SC]
            x=torch.from_numpy(np.stack([q[0] for q in XM]));m=torch.from_numpy(np.stack([q[1] for q in XM]))
            out={}
            with torch.no_grad():
                for t,net in nets.items():
                    o=net(x,m); out[t]=((torch.nn.functional.softplus(o[...,0])+1e-4).numpy(),torch.sigmoid(o[...,1]).numpy())
            dr=[t for t in nets if t.startswith("drop")]
            if len(dr)>1: out["drop_ens"]=tuple(np.mean([out[t][k] for t in dr],0) for k in(0,1))
            for t,(e,s) in out.items():
                for (sc,a,k),ei,si in zip(SC,e,s): rows.append(dict(split=sp,id=d["id"],ahi=d["ahi"],tst=d["tst"],trt=n/120,meth="gru_"+t,scen=sc,rep=k,e=float(ei.sum()),s=float(si.sum()/120),n=n/120,**{f"l{g}":float(1-a[:,g].mean()) for g in range(4)}))
                if t=="drop_ens": ep.append(dict(split=sp,id=d["id"],y=d["y"].astype(np.uint8),sl=d["sl"],**{"e_"+SC[i][0][2:]:e[i].astype(np.float32) for i in range(15)}))
    tag="_".join(sys.argv[1].split(",")); pd.DataFrame(rows).to_parquet(f"proj/results/nights_gru_{tag}.parquet")
    import pickle; pickle.dump(ep,open(f"proj/results/epochs_gru_{tag}.pkl","wb")); print("done")
