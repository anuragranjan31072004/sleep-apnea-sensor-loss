"""One run on Apnea-ECG with everything frozen. ECG-only nights are judged with the local loss model learned from the 8 complete, unscored nights."""
import sys;sys.path.insert(0,"proj/src");from predict_gru import *;from final import *;import local as lo,os
f="proj/results/nights_gru_apecg.parquet"
if not os.path.exists(f):
    nets=[]
    for t in(1,2,3): n=Net();n.load_state_dict(torch.load(f"proj/models/gru_drop_{t}.pt"));n.eval();nets.append(n)
    rows=[]
    for p in sorted(glob.glob("proj/feat/apecg/*.npz")):
        z=np.load(p);d=load(p);X,na=tens(d,mu,sd);n=len(X);SC=scen(n,p.split("/")[-1]) if z["full"] else [("W:C",whole(n,(0,0,0,1)),None)]
        XM=[masked(X,na,a) for _,a,_ in SC];x=torch.from_numpy(np.stack([q[0] for q in XM]));m=torch.from_numpy(np.stack([q[1] for q in XM]))
        with torch.no_grad(): o=[t(x,m) for t in nets]
        e=np.mean([torch.nn.functional.softplus(q[...,0]).numpy()+1e-4 for q in o],0);s=np.mean([torch.sigmoid(q[...,1]).numpy() for q in o],0)
        for (sc,a,k),ei,si in zip(SC,e,s): rows.append(dict(id=d["id"],sub=str(z["sub"]),full=bool(z["full"]),ahi=d["ahi"],trt=n/120,scen=sc,rep=k,e=ei.sum(),s=si.sum()/120,**{f"l{g}":float(1-a[:,g].mean()) for g in range(4)}))
    pd.DataFrame(rows).to_parquet(f)
D=pd.read_parquet(f);D["A0"]=D.e/D.s
M="gru_drop_ens"
def get(sp):
    d=loadn(sp);d=d[d.meth==M].copy();d["AF"]=d.id.map(d[d.scen==FULL].set_index("id").A0);return d
T,C=get("tune"),get("calib");R=Report(M);qa=conformal(R.aw,C[C.scen=="R"]);ag=conformal(R.ag,C[C.scen==FULL])
ps=lo.fit_loss(T,mixw(T));base=lo.fit_base(pd.concat([T,C])[lambda d:d.scen==FULL]);Q=lo.quant(base,ps,C[C.scen=="R"])
F=D[D.full].copy();F["AF"]=F.id.map(F[F.scen==FULL].set_index("id").A0)
print(F[F.scen.isin([FULL,"W:A+E+C","W:C"])].pivot_table(index=["id","ahi"],columns="scen",values="A0").round(1))
E=D[D.scen=="W:C"].copy();r={}
r["ignores loss"]=interval(R.ag,ag,E);r["source supervised"]=interval(R.aw,qa,E);r["source loss model"]=lo.interval(base,ps,Q,E)
out=np.zeros((3,len(E)))
for i,(k,g) in enumerate(E.iterrows()):
    c=F[F["sub"]!=g["sub"]];p=lo.fit_loss(c,mixw(c),prior=ps);out[:,i]=[x[0] for x in lo.interval(base,p,Q,E.iloc[[i]])]
r["local label-free"]=tuple(out)
for sel,nm in((np.ones(len(E),bool),"all 70"),(~E.full.values,"62 ECG-only")):
    a=E.ahi.values[sel];print(nm,"raw MAE",abs(E.A0.values[sel]-a).mean().round(2),"slope",np.polyfit(a,E.A0.values[sel],1)[0].round(2),"R2",(np.corrcoef(a,E.A0.values[sel])[0,1]**2).round(3),"bias>=30",(E.A0.values[sel]-a)[a>=30].mean().round(1),"miss point",(E.A0.values[sel]<15)[a>=15].mean().round(3))
    for k,(l,h,m) in r.items():
        l,h,m=l[sel],h[sel],m[sel];c=np.where(m>=15,1,np.where(h<15,0,2));print("  %-18s"%k,"MAE %.2f bias %.2f cov %.3f width %.1f miss %.3f rep %.3f"%(abs(m-a).mean(),(m-a).mean(),((l<=a)&(a<=h)).mean(),(h-l).mean(),(c==0)[a>=15].mean(),(c==2).mean()))
E["lo"],E["hi"],E["pt"]=out;E.to_parquet("proj/results/apecg_eval.parquet")
