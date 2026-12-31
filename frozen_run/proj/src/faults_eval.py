"""Present-but-wrong sensors: error, coverage and rule, as is / with the quality detector / if the fault were known."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *
D=rd("mgh");F=pd.read_parquet("proj/results/v4/faults.parquet");F["A0"]=F.e/F.s;F["AF"]=np.nan;R=[];Z=[]
for k in range(5):
    s=Src(D[D.fold!=k]);E=F[F.fold==k]
    for n,(l,h,m) in(("two-part",s.two(E)),("ignore",s.ign(E))): Z.append(E[["id","fault","scen","ahi","A0","hit","false","badlen"]].assign(m=n,l=l,h=h,pt=m,cov=(l<=E.ahi)&(E.ahi<=h),w=h-l,c=np.where(m>=15,1,np.where(h<15,0,2))))
Z=pd.concat(Z);cl=lambda a:np.digitize(a,[5,15,30]);print("patients",Z.id.nunique(),"with AHI>=15",Z[Z.ahi>=15].id.nunique(),"severe",Z[Z.ahi>=30].id.nunique())
for (f,sc,m),g in Z.groupby(["fault","scen","m"]):
    if m=="ignore" and sc!="as is":continue
    g=g.sort_values("id");n=len(g);r=np.random.default_rng(7);ix=r.integers(0,n,(2000,n));ae=abs(g.pt-g.ahi).values;p=(g.ahi>=15).values;ci=lambda v:np.percentile(v[ix].mean(1),[2.5,97.5]);v=g["cov"].values.astype(float)
    R.append(dict(fault=f,mode=sc,interval=m,n=n,MAE=ae.mean(),MAE_lo=ci(ae)[0],MAE_hi=ci(ae)[1],acc=(cl(g.pt)==cl(g.ahi)).mean(),bias=(g.pt-g.ahi).mean(),bias_severe=(g.pt-g.ahi)[g.ahi>=30].mean(),bias_normal=(g.pt-g.ahi)[g.ahi<5].mean(),cov=v.mean(),cov_lo=ci(v)[0],cov_hi=ci(v)[1],width=g.w.mean(),missed=(g.c[p]==0).mean(),repeat=(g.c==2).mean(),falsepos=(g.c[~p]==1).mean(),found=g.hit.mean(),false_alarm=g["false"].mean()))
R=pd.DataFrame(R);R.to_csv("proj/results/v4/faults.csv",index=False);print(R.round(3).drop(columns=["n","MAE_lo","MAE_hi","cov_lo","cov_hi"]).to_string(index=False))
