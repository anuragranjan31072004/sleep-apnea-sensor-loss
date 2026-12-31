"""Alternative designs against the network used, all trained on the same 390 patients, tested on the same 390 (folds 1 and 2)."""
import sys;sys.path.insert(0,"proj/src");a_=sys.argv;sys.argv=["x"];from arch import *;from cvpred import *
torch.set_num_threads(1);ps,f=folds();T=[k for k in("base","fusion","transformer","tcn","noflag") if k=="base" or all(os.path.exists(f"proj/models/ar_{k}_{j}_1.pt") for j in(0,1))];R=[];print(T)
for k in(0,1):
    N=[]
    for t in T: n=make(t);n.load_state_dict(torch.load(f"proj/models/lc390_{k}.pt" if t=="base" else f"proj/models/ar_{t}_{k}_1.pt"));n.eval();N.append(n)
    for p,g in zip(ps,f):
        if g!=k:continue
        l=night(p,mu,sd);n=len(l[0]);SC=[("none",whole(n,(1,1,1,1)),0),("SpO2 lost",whole(n,(0,1,1,1)),0)]+[s for s in scen(n,l[6],5) if s[0]=="R"];q=sums(l,SC,N)
        E=np.concatenate([q,q[:len([t for t in T if t!="noflag"])].mean(0,keepdims=True)])
        for t,e in zip(T+["average of designs"],E): R+=[dict(id=l[6],ahi=l[5],meth=t,scen=s,A0=float(a/b)) for (s,_,_),(a,b) in zip(SC,e)]
R=pd.DataFrame(R);R.to_parquet("proj/results/v4/arch.parquet");cl=lambda x:np.digitize(x,[5,15,30]);R["e"]=abs(R.A0-R.ahi);R["k"]=(cl(R.A0)==cl(R.ahi)).astype(float);M=R.groupby(["meth","scen","id"])[["e","k"]].mean();r=np.random.default_rng(7);O=[]
for s in("none","SpO2 lost","R"):
    b=M.loc["base",s]
    for t in T+["average of designs"]:
        z=M.loc[t,s];ix=r.integers(0,len(z),(2000,len(z)));d=(z.e-b.e).values;ci=lambda v:np.percentile(v[ix].mean(1),[2.5,97.5]);O.append(dict(design=t,scenario=s,n=len(z),MAE=z.e.mean(),acc=100*z.k.mean(),d_MAE=d.mean(),lo=ci(d)[0],hi=ci(d)[1],d_acc=100*(z.k-b.k).mean(),acc_lo=100*ci((z.k-b.k).values)[0],acc_hi=100*ci((z.k-b.k).values)[1]))
O=pd.DataFrame(O);O.to_csv("proj/results/v4/architectures.csv",index=False);print(O.round(2).to_string())
