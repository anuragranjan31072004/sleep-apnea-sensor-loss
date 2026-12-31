"""Interval methods learned at Boston and applied at another site without local scoring; then with k local scored nights.  usage: sir_shift.py ucd|athens [ids.txt]"""
import sys;site=sys.argv[1];idf=sys.argv[2] if len(sys.argv)>2 else None;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from robust import *
import lightgbm as lgb,warnings;warnings.filterwarnings("ignore");from sklearn.linear_model import LogisticRegression
from night import wq as wq_,pw
D["fold"]=D.fold;s,C=setup(99);U=rd(site);U=U[U.id.isin(open(idf).read().split())] if idf else U
LL=["l0","l1","l2","l3"];fx=lambda d:np.c_[np.sqrt(np.maximum(d.A0.values,0)),d[LL].values,d.trt.values,(d.s/d.trt).values,d.e.values/d.trt.values];cv=lambda d:np.c_[np.sqrt(d.A0.values),d.trt.values,(d.s/d.trt).values,d[LL].values]
def Qw(r,w,wt,a):                                   # weighted conformal quantile, one weight for each test night
    o=np.argsort(r);c=np.cumsum(w[o]);i=np.searchsorted(c,a*(c[-1]+wt));return np.where(i<len(r),r[o][np.minimum(i,len(r)-1)],np.inf)
s.WE=U[U.scen.str.startswith("W")];O={}
def methods(E,al=.1):
    o={"plain":s.ign(E,al),"mask-conditional":s.msk(E,al),"two-part":s.two(E,al),"stricter level":rint(s,C,E,al)}
    T=D[(D.scen=="R")|D.scen.str.startswith("W")];g=fit(T,pw(T));o["one-stage"]=interval(g,conformal(g,s.C,al),E)
    # quantile regression, conformal: fit on half of Boston, calibrate on the other, both ways
    ids=np.random.default_rng(5).permutation(sorted(D.id.unique()));A=set(ids[:len(ids)//2]);L=[]
    for h in(0,1):
        tr=T[T.id.isin(A)==(h==0)];ca=s.C[s.C.id.isin(A)!=(h==0)];G=[lgb.train(dict(objective="quantile",alpha=q,learning_rate=.05,num_leaves=15,min_child_samples=200,verbosity=-1,num_threads=2,seed=1),lgb.Dataset(fx(tr),np.sqrt(tr.ahi.values),weight=pw(tr)),200) for q in(al/2,1-al/2)];y=np.sqrt(ca.ahi.values);r=np.maximum(G[0].predict(fx(ca))-y,y-G[1].predict(fx(ca)));c=wq_(r,pw(ca),1-al);L.append((G[0].predict(fx(E))-c,G[1].predict(fx(E))+c))
    m=o["two-part"][2];o["quantile regression"]=(np.minimum(np.maximum(np.mean([x[0] for x in L],0),0)**2,m),np.maximum(np.maximum(np.mean([x[1] for x in L],0),0)**2,m),m)
    # weighted conformal (covariate shift): density ratio from a logistic model on unscored covariates
    for f_ in E.scen.unique():pass
    X=s.C;l=np.empty(len(E));h=np.empty(len(E));m0,s0=lo.musd(s.base,s.ps,X);r=(np.sqrt(X.ahi.values)-m0)/s0;me,se=lo.musd(s.base,s.ps,E);ess=[]
    for z in E.scen.unique():
        q=(E.scen==z).values;src=X if z=="R" else (D[D.scen==z] if (D.scen==z).any() else X);ms,ss=lo.musd(s.base,s.ps,src);rs=(np.sqrt(src.ahi.values)-ms)/ss;a_=cv(src);b_=cv(E[q]);mu,sd=a_.mean(0),a_.std(0)+1e-6;Y=np.r_[np.zeros(len(a_)),np.ones(len(b_))];lr=LogisticRegression(C=1.,max_iter=2000).fit((np.r_[a_,b_]-mu)/sd,Y,sample_weight=np.r_[pw(src)/len(set(src.id)),pw(E[q])/len(set(E[q].id))]);pr=lambda x:np.clip(np.exp(lr.decision_function((x-mu)/sd)),1e-3,50);w=pr(a_)*pw(src);wt=pr(b_);l[q]=-Qw(-rs,w,wt,1-al/2);h[q]=Qw(rs,w,wt,1-al/2);ess.append((z,round(w.sum()**2/(w**2).sum()/len(w)*len(set(src.id)),1)))
    o["weighted"]=(np.maximum(me+np.maximum(l,-9)*se,0)**2,np.minimum(np.maximum(me+np.minimum(h,9)*se,0)**2,200),np.maximum(me,0)**2);print("effective patients after weighting",ess[-1],[x for x in ess if x[0] in(FULL,"W:A+E+C","R")]);return o
KS=[FULL,"W:S+E+C","W:S+A+C","W:A+E+C","W:C","R"];E=U[U.scen.isin(KS)].reset_index(drop=True);R=[];Mth=methods(E);cl=lambda a:np.digitize(a,[5,15,30]);z0=np.zeros(len(E))
Mth["always report"]=(z0,z0,E.A0.values);
print(site,"patients",E.id.nunique(),"classes",np.bincount(cl(E.groupby("id").ahi.first()),minlength=4))
for z in KS:
    e=E[E.scen==z];g=e.groupby("id").agg(a=("ahi","first"),p=("A0","mean"));a,p=g.a.values,g.p.values;b=np.polyfit(p,a,1);print(z,"raw MAE %.2f bias %.2f R2 %.3f acc %.3f slope(est on truth) %.3f slope(truth on est) %.3f R2/k %.3f"%(abs(e.A0-e.ahi).groupby(e.id).mean().mean(),(p-a).mean(),np.corrcoef(a,p)[0,1]**2,(cl(e.A0)==cl(e.ahi)).mean(),np.polyfit(a,p,1)[0],b[0],np.corrcoef(a,p)[0,1]**2/b[0]),"bias by class",[(int((cl(a)==j).sum()),round((p-a)[cl(a)==j].mean(),1)) for j in range(4) if (cl(a)==j).any()],"severe <30: %.3f <15: %.3f"%((e.A0<30)[e.ahi>=30].groupby(e.id[e.ahi>=30]).mean().mean(),(e.A0<15)[e.ahi>=30].groupby(e.id[e.ahi>=30]).mean().mean()))
def tab(name,q,k=0):
    for z in KS:
        if z not in q.index.get_level_values(0):continue
        o=summ(q,z,1000);g=q.loc[z];c=cl(g.ahi.values.astype(float));R.append(dict(site=site,k=k,method=name,loss=z,n=len(g),**{f"{x}{t}":v for x in("cov","width","miss","fp","rep","ae") for t,v in zip(("","_lo","_hi"),o[x])},**{f"cov{j}":g["cov"].astype(float)[c==j].mean() for j in range(4)}))
for n,x in Mth.items():
    c=(E.A0.values>=15).astype(int) if n=="always report" else None;tab(n,per(E,*x,c))
c4=r4(E,E.A0.values);tab("four-hour",per(E,z0,z0,E.A0.values,c4))
for n in("two-part","stricter level"):l,h,m=Mth[n];tab(n+", conservative",per(E,l,h,m,np.where(l>=15,1,np.where(h<15,0,2))))
ids=np.array(sorted(E.id.unique()));qs=lo.quant(s.base,s.ps,s.C,.1);s.ps,_p=s.ps2,s.ps;qr=qrob(s,C,.1,CAL);s.ps=_p
for k in(10,25,50):
    if k>=len(ids)*.6:continue
    A={}
    for j in range(20):
        p=np.random.default_rng([k,j]).permutation(ids);b=lo.fit_base_local(s.F,U[U.id.isin(p[:k])&(U.scen==FULL)]);t=E[~E.id.isin(p[:k])]
        A.setdefault("two-part",[]).append(per(t,*lo.interval(b,s.ps,qs,t)).astype(float));A.setdefault("stricter level",[]).append(per(t,*lo.interval(b,s.ps2,qr,t)).astype(float))
    for n,v in A.items():tab(n,pd.concat(v).groupby(level=[0,1]).mean(),k)
R=pd.DataFrame(R);R.to_csv(f"proj/results/v5/shift_{site}{'_'+idf.split('/')[-1][:-4] if idf else ''}.csv",index=False)
for z in(FULL,"W:A+E+C","R"):print(z);print(R[R.loss==z][["k","method","n","cov","cov_lo","cov_hi","width","miss","fp","rep","ae","cov0","cov1","cov2","cov3"]].round(3).to_string(index=False))
