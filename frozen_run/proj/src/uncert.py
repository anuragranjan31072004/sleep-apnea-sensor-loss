"""Interval methods compared on the same out-of-fold estimates (974 patients). Fitted on four folds, tested on the fifth."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *;import lightgbm as lgb
D=rd("mgh");LL=["l0","l1","l2","l3"]
def fx(d): u=np.sqrt(np.maximum(d.A0.values,0));return np.c_[u,d[LL].values,d.trt.values,(d.s/d.trt).values,d.e.values/d.trt.values]
def sel(K): return K[(K.scen=="R")|K.scen.str.startswith("W")|K.scen.str.startswith("P")]
def cv_scores(s,K,fit_,sc_):            # split inside the source: fit on half of the patients, calibrate on the other half, both ways
    ids=np.array(sorted(K.id.unique()));h=np.random.default_rng(5).permutation(ids);A=set(h[:len(h)//2]);return K[K.id.isin(A)],K[~K.id.isin(A)]
def Q(r,w,a): return -wq_(-r,w,1-a/2),wq_(r,w,1-a/2)
from night import wq as wq_,pw
ALS=(.02,.05,.1,.2);O={}
for k in range(5):
    K=D[D.fold!=k];E=D[(D.fold==k)];s=Src(K);s.WE=E[E.scen.str.startswith("W")];F1,F2=cv_scores(s,K,None,None);half=[(F1,F2),(F2,F1)]
    # quantile boosting, conformalised (CQR), two halves averaged
    CQ={a:[] for a in ALS}
    for tr,ca in half:
        T=sel(tr);w=pw(T);C=ca[ca.scen=="R"]
        for a in ALS:
            g=[lgb.train(dict(objective="quantile",alpha=q,learning_rate=.05,num_leaves=15,min_child_samples=200,verbosity=-1,num_threads=1,seed=1),lgb.Dataset(fx(T),np.sqrt(T.ahi.values),weight=w),200) for q in(a/2,1-a/2)]
            y=np.sqrt(C.ahi.values);r=np.maximum(g[0].predict(fx(C))-y,y-g[1].predict(fx(C)));c=wq_(r,pw(C),1-a);CQ[a].append((g[0].predict(fx(E))-c,g[1].predict(fx(E))+c))
    for a in ALS:
        l,h,m=s.two(E,a);O.setdefault(("two-part",a),[]).append(per(E,l,h,m));O.setdefault(("ignore",a),[]).append(per(E,*s.ign(E,a)));O.setdefault(("treat as lost",a),[]).append(per(E,*s.msk(E,a)))
        lq,hq=[np.maximum(np.mean([c[j] for c in CQ[a]],0),0)**2 for j in(0,1)];O.setdefault(("quantile boosting",a),[]).append(per(E,np.minimum(lq,m),np.maximum(hq,m),m))
        # one-stage heteroscedastic fit straight to the reference
        T=K[(K.scen=="R")|K.scen.str.startswith("W")];g=fit(T,pw(T));O.setdefault(("one-stage",a),[]).append(per(E,*interval(g,conformal(g,s.C,a),E)))
        # strict split two-part: coefficients on one half, quantile on the other
        R=[]
        for tr,ca in half: z=Src(tr);q=lo.quant(z.base,z.ps,ca[ca.scen=="R"],a);R.append(lo.interval(z.base,z.ps,q,E))
        O.setdefault(("two-part, strict split",a),[]).append(pd.concat([per(E,*x) for x in R]).groupby(level=[0,1]).mean())
        # localised conformal: quantile from calibration nights with a similar loss vector
        C=pd.concat([s.C,s.F]);b=lo.musd(s.base,s.ps,C);y=np.sqrt(C.ahi.values);fm=fit(s.F,np.ones(len(s.F)),False);mu0=lambda d:d.A0.values
        u,M,Z=lo.des(C);kk=M.shape[1];cen=np.maximum(s.base[0]+s.base[1]*np.maximum(u+M@s.ps[:kk],0),0);r=y-cen;cL=C[LL].values;u,M,Z=lo.des(E);ce=np.maximum(s.base[0]+s.base[1]*np.maximum(u+M@s.ps[:kk],0),0);eL=E[LL].values;W0=pw(C);lo_=np.empty(len(E));hi_=np.empty(len(E));uq,iv=np.unique(np.round(eL,2),axis=0,return_inverse=True);iv=iv.ravel()
        for j,v in enumerate(uq):
            w=W0*np.exp(-((cL-v)**2*np.array([1,.5,.5,.25])).sum(1)/(2*.15**2));lo_[iv==j],hi_[iv==j]=(-wq_(-r,w,1-a/2),wq_(r,w,1-a/2)) if w.sum()>1/a*2 else (-9,9)
        O.setdefault(("localised",a),[]).append(per(E,np.maximum(ce+lo_,0)**2,np.minimum(np.maximum(ce+hi_,0)**2,120),ce**2))
    print("fold",k,flush=True)
O={k:pd.concat(v).sort_index() for k,v in O.items()};pickle.dump(O,open("proj/results/v4/uncert.pkl","wb"))
cl=lambda a:np.digitize(a,[5,15,30]);R=[]
for (m,a),q in O.items():
    for sc in sorted(set(q.index.get_level_values(0))):
        o=summ(q,sc,500);z=q.loc[sc];c=cl(z.ahi.values);R.append(dict(method=m,level=1-a,scenario=sc,n=len(z),**{f"{x}{t}":v for x in("cov","width","miss","rep","fp") for t,v in zip(("","_lo","_hi"),o[x])},**{f"cov_class{j}":z["cov"].astype(float)[c==j].mean() for j in range(4)}))
R=pd.DataFrame(R);R.to_csv("proj/results/v4/uncertainty_methods.csv",index=False)
W=R[(R.level==.9)&R.scenario.str.startswith("W")].groupby("method").agg(lo=("cov","min"),hi=("cov","max"),mean=("cov","mean"),width=("width","mean"));W["gap"]=[abs(R[(R.level==.9)&R.scenario.str.startswith("W")&(R.method==m)]["cov"]-.9).mean() for m in W.index];print(W.round(3))
print(R[(R.level==.9)&R.scenario.isin([FULL,"W:A+E+C","R","M"])][["method","scenario","cov","width","miss","rep","fp","cov_class0","cov_class1","cov_class2","cov_class3"]].round(3).to_string())
