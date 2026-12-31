"""Clinical subgroups read from the recordings themselves, and whether sex and age still matter once severity is fixed."""
import sys,glob;sys.path.insert(0,"proj/src");import numpy as np,pandas as pd,statsmodels.api as sm,re
Z=pd.read_parquet("proj/results/v5/boston_int.parquet");pt=pd.read_csv("proj/results/v4/patients.csv").set_index("id");rng=np.random.default_rng(7);X=[]
for p in glob.glob("proj/data/mgh/*.npz"):
    i=p.split("/")[-1][:-4]
    if i not in pt.index:continue
    d=np.load(p);S=d["stage"];ev=d["ev_t"];k=d["ev_k"];n=len(S);j=(ev.mean(1)//30).astype(int) if len(ev) else np.zeros(0,int);ok=(j<n);j,k=j[ok],k[ok];sl=S[j]>0;k=k[sl];j=j[sl];sp=d["spo2"][:n*30].reshape(n,30);w=(S>0)[:,None]&(sp>50)&(sp<=100);rem=S==4;ap=np.array([x.startswith(("central","obstructive","mixed")) for x in k]);ce=np.array([x.startswith(("central","mixed")) for x in k])
    X.append(dict(id=i,eff=(S>0).sum()/max((S>=0).sum(),1),t90=((sp<90)&w).sum()/max(w.sum(),1),cen=ce.sum()/max(len(k),1),cen_ap=(ce.sum()/ap.sum()) if ap.sum() else 0,n_ap=ap.sum(),remahi=(S[j]==4).sum()/max(rem.sum()/120,1e-9) if rem.sum()>=60 else np.nan,nremahi=((S[j]>0)&(S[j]<4)).sum()/max(((S>0)&(S<4)).sum()/120,1e-9)))
X=pd.DataFrame(X).set_index("id").join(pt[["age","sex","ahi"]]);X.to_csv("proj/results/v5/boston_clinical.csv");print(len(X),X[["eff","t90","cen"]].describe().round(3).to_string())
G=[("Sleep efficiency below 70%",X.eff<.7),("Sleep efficiency 70% or more",X.eff>=.7),("SpO2 below 90% for over 10% of sleep",X.t90>.1),("SpO2 below 90% for 1 to 10%",(X.t90>.01)&(X.t90<=.1)),("SpO2 below 90% for up to 1%",X.t90<=.01),("Half or more of events central or mixed (AHI>=5)",(X.cen>=.5)&(X.ahi>=5)),("Mostly obstructive or hypopnea (AHI>=5)",(X.cen<.5)&(X.ahi>=5)),("REM AHI at least twice NREM (AHI>=5)",(X.remahi>=2*X.nremahi)&(X.ahi>=5)),("Women 65+",(X.sex=="F")&(X.age>=65)),("Women <65",(X.sex=="F")&(X.age<65)),("Men 65+",(X.sex=="M")&(X.age>=65)),("Men <65",(X.sex=="M")&(X.age<65))];R=[]
for sc in("R","W:S+A+E+C","W:A+E+C"):
    z=Z[Z.scen==sc]
    def pp(n):
        m,h,l=z[n+"_m"],z[n+"_h"],z[n+"_l"];return pd.DataFrame(dict(id=z.id.values,miss=(m<15).values&(h<15).values,over=(m>=15).values,rep=((m<15)&(h>=15)).values,cov=((l<=z.ahi)&(z.ahi<=h)).values,err=(m-z.ahi).values)).astype({k:float for k in("miss","over","rep","cov")}).groupby("id").mean()
    T,S_=pp("two"),pp("str")
    for n,q in G:
        i=X.index[q];t=T.loc[i];p=(X.ahi[i]>=15).values;ci=lambda v:"%.1f [%.1f, %.1f]"%(100*v.mean(),*np.percentile([100*v[rng.integers(0,len(v),len(v))].mean() for _ in range(1000)],[2.5,97.5])) if len(v) else "-"
        R.append(dict(loss=sc,group=n,n=len(i),n15=int(p.sum()),ahi=round(X.ahi[i].mean(),1),bias=round(t.err.mean(),2),cover=ci(t["cov"].values),strict_cover=round(100*S_.loc[i,"cov"].mean(),1),under=ci(t.miss.values[p]),strict_under=round(100*S_.loc[i,"miss"][p].mean(),1) if p.any() else np.nan,over=ci(t.over.values[~p]),rep=ci(t.rep.values)))
R=pd.DataFrame(R);R.to_csv("proj/results/v5/subgroups2.csv",index=False);print(R.to_string(index=False))
# adjusted: signed error and coverage on sex, age, severity, efficiency, central share, T90; robust errors
for sc in("R","W:A+E+C"):
    z=Z[Z.scen==sc].assign(err=lambda d:d.two_m-d.ahi,cov=lambda d:((d.two_l<=d.ahi)&(d.ahi<=d.two_h)).astype(float)).groupby("id")[["err","cov"]].mean().join(X);z=z[z.sex.isin(["M","F"])];D=pd.DataFrame(dict(const=1.,woman=(z.sex=="F").astype(float),age10=(z.age-55)/10,ahi10=(z.ahi-z.ahi.mean())/10,ahi10sq=((z.ahi-z.ahi.mean())/10)**2,eff10=(z.eff-z.eff.mean())*10,central10=(z.cen-z.cen.mean())*10,t90_10=(z.t90-z.t90.mean())*10))
    for y in("err","cov"):
        f=sm.OLS(z[y]*(100 if y=="cov" else 1),D).fit(cov_type="HC3");print(sc,y,"n",len(z));print(pd.DataFrame(dict(b=f.params,lo=f.conf_int()[0],hi=f.conf_int()[1],p=f.pvalues)).round(3).to_string())
