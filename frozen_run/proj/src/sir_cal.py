"""(a) Is the network a conditional mean? E[A | estimate] against the estimate. (b) Is the bias linear in the true AHI, as -(1-R2)(a-mean) says? (c) subgroups (d) scorer variability (e) cost and repeat burden."""
import numpy as np,pandas as pd,glob,sys
from scipy import stats
sys.path.insert(0,"proj/src");Z=pd.read_parquet("proj/results/v5/boston_int.parquet");rng=np.random.default_rng(7);FULL="W:S+A+E+C"
out=open("proj/results/v5/cal.txt","w")
def P(*a):
    s=" ".join(str(x) for x in a);print(s);out.write(s+"\n")
SC={FULL:"none","W:S+E+C":"airflow","W:S+A+C":"effort","W:S+A+E":"ECG","W:A+E+C":"SpO2","W:C":"only ECG"}
D=pd.read_parquet("proj/results/cvn_mgh_1-2.parquet");D["A0"]=D.e/D.s
P("== a. slope and intercept of A on the estimate (1 and 0 if calibrated); joint test; gap by tenth of the estimate")
R=[]
for sc in sorted(D.scen[D.scen.str.startswith("W")].unique()):
    z=D[D.scen==sc].groupby("id").agg(A=("ahi","first"),E=("A0","mean"));e,a=z.E.values,z.A.values;n=len(z)
    def f(i):
        b,c=np.polyfit(e[i],a[i],1);return b,c,(a[i]-e[i]).mean()
    B=np.array([f(rng.integers(0,n,n)) for _ in range(1000)]);b=f(np.arange(n));q=pd.qcut(e,10,labels=False);g=pd.DataFrame(dict(q=q,e=e,a=a)).groupby("q").mean();cal=np.abs(g.a-g.e).mean();mx=(g.a-g.e).iloc[np.abs(g.a-g.e).values.argmax()]
    R2=np.corrcoef(a,e)[0,1]**2;R.append(dict(sensors=sc[2:],slope=b[0],slo=np.percentile(B[:,0],2.5),shi=np.percentile(B[:,0],97.5),icept=b[1],ilo=np.percentile(B[:,1],2.5),ihi=np.percentile(B[:,1],97.5),mean_gap=b[2],cal_error=cal,worst=mx,R2=R2,comp=np.polyfit(a,e,1)[0],var_ratio=e.var()/a.var()))
    if sc in(FULL,"W:A+E+C","W:C"):P(sc,"tenths (estimate, truth):",[(round(x,1),round(y,1)) for x,y in zip(g.e,g.a)])
R=pd.DataFrame(R);R.to_csv("proj/results/v5/calibration.csv",index=False);P(R.round(3).to_string(index=False));P("subsets whose slope CI holds 1:",((R.slo<=1)&(R.shi>=1)).sum(),"of 15; median cal error",R.cal_error.median().round(2))
P("== b. bias by true AHI: observed against the straight line")
bins=[0,2.5,5,10,15,20,30,40,60,200]
for sc in(FULL,"W:A+E+C","W:C"):
    z=D[D.scen==sc].groupby("id").agg(A=("ahi","first"),E=("A0","mean"));r2=np.corrcoef(z.A,z.E)[0,1]**2;m=z.A.mean();z["l"]=-(1-r2)*(z.A-m);z["b"]=z.E-z.A;z["q"]=pd.cut(z.A,bins);g=z.groupby("q",observed=True).agg(n=("A","size"),A=("A","mean"),obs=("b","mean"),line=("l","mean"),se=("b","sem"));g["diff"]=g.obs-g.line;P(sc,"R2",round(r2,3),"mean gap",(g["diff"].abs()*g.n).sum()/g.n.sum());P(g.round(2).to_string());g.to_csv(f"proj/results/v5/bias_{sc[2:].replace('+','')}.csv")
    a=z.A.values;b=z.b.values;c2=np.polyfit(a,b,2);F=((b-np.polyval(np.polyfit(a,b,1),a))**2).sum(),((b-np.polyval(c2,a))**2).sum();P("quadratic term p",1-stats.f.cdf((F[0]-F[1])/(F[1]/(len(a)-3)),1,len(a)-3))
P("== c. subgroups, random failures and no loss, two-part interval")
pt=pd.read_csv("proj/results/v4/patients.csv")[["id","age","sex"]];Y=Z.merge(pt,on="id",how="left");Y["grp"]=pd.cut(Y.age,[0,45,65,200],labels=["<45","45-64",">=65"],right=False);R=[]
Y["sev"]=np.digitize(Y.ahi,[5,15,30])
for sc in(FULL,"R","W:A+E+C"):
    y=Y[Y.scen==sc]
    for nm,q in [("all",y.id.notna()),("men",y.sex=="M"),("women",y.sex=="F")]+[(f"age {g}",y.grp==g) for g in("<45","45-64",">=65")]+[(f"sev {i}",y.sev==i) for i in range(4)]:
        x=y[q];c=np.where(x.two_m>=15,1,np.where(x.two_h<15,0,2));con=np.where(x.two_l>=15,1,np.where(x.two_h<15,0,2));g=pd.DataFrame(dict(id=x.id.values,p=x.ahi.values>=15,ae=abs(x.two_m-x.ahi).values,bias=(x.two_m-x.ahi).values,cov=((x.two_l<=x.ahi)&(x.ahi<=x.two_h)).values,cov2=((x.str_l<=x.ahi)&(x.ahi<=x.str_h)).values,w=(x.two_h-x.two_l).values,miss=c==0,over=c==1,rep=c==2,crep=con==2,cover=con==1)).astype({k:float for k in("cov","cov2","miss","over","rep","crep","cover")}).groupby("id").mean();n=len(g);pp=g.p>0
        ci=lambda v:"%.1f [%.1f, %.1f]"%(100*v.mean(),*np.percentile([100*v.values[rng.integers(0,len(v),len(v))].mean() for _ in range(1000)],[2.5,97.5])) if len(v) else "-"
        R.append(dict(loss=sc,group=nm,n=n,n15=int(pp.sum()),MAE=round(g.ae.mean(),2),bias=round(g.bias.mean(),2),cover=ci(g["cov"]),stricter=round(100*g.cov2.mean(),1),width=round(g.w.mean(),1),under=ci(g.miss[pp]),over=ci(g.over[~pp]),repeat=ci(g.rep),cons_over=round(100*g.cover[~pp].mean(),1) if (~pp).any() else np.nan,cons_repeat=round(100*g.crep.mean(),1)))
R=pd.DataFrame(R);R.to_csv("proj/results/v5/subgroups.csv",index=False);P(R.to_string(index=False))
P("== d. scorer variability: variance components from 5 patients x 12 scorers, carried to 974 patients")
H=np.stack([np.load(p)["ahi12"] for p in sorted(glob.glob("proj/feat/ipa/*.npz"))]);q=np.sqrt(H);def_=q-q.mean(1,keepdims=True);sc_=def_.mean(0);v_s=max(sc_.var(ddof=1)-(def_-sc_).var()*60/44/5,0);v_r=((def_-sc_)**2).sum()/(4*11);P("sqrt scale: scorer SD",np.sqrt(v_s).round(3),"residual SD",np.sqrt(v_r).round(3))
a=Z[Z.scen==FULL].set_index("id").ahi.values;cl=lambda x:np.digitize(x,[5,15,30]);e=Z[Z.scen==FULL].set_index("id").two_m.values
def sim(vs,vr):
    o=[]
    for _ in range(300):
        x=np.maximum(np.sqrt(a)+rng.normal(0,np.sqrt(vs))+rng.normal(0,np.sqrt(vr),len(a)),0)**2;y=np.maximum(np.sqrt(a)+rng.normal(0,np.sqrt(vs))+rng.normal(0,np.sqrt(vr),len(a)),0)**2;o.append(((cl(x)==cl(y)).mean(),abs(x-y).mean(),(cl(x)==cl(e)).mean(),((x>=15)==(y>=15)).mean()))
    return np.array(o)
s=sim(v_s,v_r);P("two simulated scorers, 974 patients: same class",s[:,0].mean().round(3),"MAE",s[:,1].mean().round(2),"same side of 15",s[:,3].mean().round(3),"model vs a new scorer",s[:,2].mean().round(3))
B=[]
for _ in range(200):
    h=q[rng.integers(0,5,5)][:,rng.integers(0,12,12)];d=h-h.mean(1,keepdims=True);s_=d.mean(0);vr=((d-s_)**2).sum()/44;vs=max(s_.var(ddof=1)-vr/5,0);x=np.maximum(np.sqrt(a)+rng.normal(0,np.sqrt(vs))+rng.normal(0,np.sqrt(vr),len(a)),0)**2;y=np.maximum(np.sqrt(a)+rng.normal(0,np.sqrt(vs))+rng.normal(0,np.sqrt(vr),len(a)),0)**2;B.append(((cl(x)==cl(y)).mean(),abs(x-y).mean()))
P("bootstrap over patients and scorers, same class",np.percentile(np.array(B)[:,0],[2.5,97.5]).round(3),"MAE",np.percentile(np.array(B)[:,1],[2.5,97.5]).round(2))
i,j=np.triu_indices(12,1);ms_p=12*q.mean(1).var(ddof=1);ms_s=5*q.mean(0).var(ddof=1);ms_e=v_r;P("ICC(2,1) sqrt AHI",(ms_p-ms_e)/(ms_p+11*ms_e+12*(ms_s-ms_e)/5),"pairs",len(i)*5)
out.close()
