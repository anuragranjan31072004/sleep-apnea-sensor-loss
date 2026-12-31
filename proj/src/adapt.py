"""How many unscored nights are needed? Ten scored nights throughout; 0 to 200 unscored nights; plain, safeguarded, and pooled gate. Dublin (leave one patient out) and four equipment changes, both halves."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *
LS="W:A+E+C"
def safe(a,b): i=(b[1]-b[0])>(a[1]-a[0]);return tuple(np.where(i,y,x) for x,y in zip(a,b))
D=rd("mgh");S=json.load(open("proj/results/split.json"))["split"];dv={p.split("/")[-1][:-4] for k in("train","tune") for p in S[k]};O=[]
def put(site,n,m,q,**k):
    for z in(LS,"R"): g=q.loc[z];O.append(dict(site=site,unscored=n,method=m,scenario=z,cov=g["cov"].astype(float).mean(),width=g.width.mean(),rep=g.rep.astype(float).mean(),miss=g[g.ahi>=15].miss.astype(float).mean(),bias=g.bias.mean(),**k))
s=Src(D[D.id.isin(dv)]);Q=lo.quant(s.base,s.ps,s.C,.1)
for nm in("all","flow","belts","oximeter"):
    X=af(pd.read_parquet(f"proj/results/cvd_{nm}.parquet"))
    for half,(c,t) in dict(first=("calib","test"),swapped=("test","calib")).items():
        A,E=X[X.split==c],X[X.split==t];E=E[E.scen.isin([LS,"R",FULL])];ids=np.array(sorted(A.id.unique()))
        for j in range(5):
            pid=np.random.default_rng([10,j]).permutation(ids);b=lo.fit_base_local(s.F,A[A.id.isin(pid[:10])&(A.scen==FULL)]);a=lo.interval(b,s.ps,Q,E);put(nm+"/"+half,0,"scored only",per(E,*a),draw=j)
            for n in(5,10,20,50,100,200): un=A[A.id.isin(pid[-n:])];p=lo.fit_loss(un,mixw(un),prior=s.ps);bb=lo.interval(b,p,Q,E);put(nm+"/"+half,n,"local",per(E,*bb),draw=j);put(nm+"/"+half,n,"safeguard",per(E,*safe(a,bb)),draw=j)
s=Src(D);Q=lo.quant(s.base,s.ps,s.C,.1);U=rd("ucd");U=U[U.scen.str.startswith("W")|(U.scen=="R")];uid=np.array(sorted(U.id.unique()))
for j in range(10):
    P={}
    for i in uid:
        oth=np.random.default_rng([10,j,int(i[-3:])]).permutation([x for x in uid if x!=i]);t=U[(U.id==i)&U.scen.isin([LS,"R"])];b=lo.fit_base_local(s.F,U[U.id.isin(oth[:10])&(U.scen==FULL)]);a=lo.interval(b,s.ps,Q,t);P.setdefault((0,"scored only"),[]).append(per(t,*a))
        for n in(5,10,20,24): un=U[U.id.isin(oth[-n:])];bb=lo.interval(b,lo.fit_loss(un,mixw(un),prior=s.ps),Q,t);P.setdefault((n,"local"),[]).append(per(t,*bb));P.setdefault((n,"safeguard"),[]).append(per(t,*safe(a,bb)))
    for (n,m),v in P.items(): put("Dublin",n,m,pd.concat(v).sort_index(),draw=j)
O=pd.DataFrame(O);O.to_csv("proj/results/v4/adaptation.csv",index=False);O["grp"]=np.where(O.site=="Dublin","Dublin",np.where(O.site.str.contains("all|oximeter"),"oximeter changed","airflow or belts changed"))
print(O.groupby(["scenario","grp","unscored","method"])[["cov","width","rep"]].mean().round(3).to_string())
