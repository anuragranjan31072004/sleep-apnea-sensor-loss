"""Interval methods compared on the same out-of-fold estimates (974 patients). Fitted and calibrated on separate parts of the calibration fold, tested on the test fold."""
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
    s=Src(KD(k));E=D[D.fold==k];s.WE=E[E.scen.str.startswith("W")];T=sel(s.K);w=pw(T);C=s.C
    for a in ALS:
        l,h,m=s.two(E,a);O.setdefault(("two-part",a),[]).append(per(E,l,h,m));O.setdefault(("ignore",a),[]).append(per(E,*s.ign(E,a)));O.setdefault(("treat as lost",a),[]).append(per(E,*s.msk(E,a)))
        g=[lgb.train(dict(objective="quantile",alpha=q,learning_rate=.05,num_leaves=15,min_child_samples=100,verbosity=-1,num_threads=1,seed=1),lgb.Dataset(fx(T),np.sqrt(T.ahi.values),weight=w),200) for q in(a/2,1-a/2)]
        y=np.sqrt(C.ahi.values);r=np.maximum(g[0].predict(fx(C))-y,y-g[1].predict(fx(C)));c=wq_(r,pw(C),1-a);lq=np.maximum(g[0].predict(fx(E))-c,0)**2;hq=np.maximum(g[1].predict(fx(E))+c,0)**2
        O.setdefault(("quantile boosting",a),[]).append(per(E,np.minimum(lq,m),np.maximum(hq,m),m))
        Y=s.K[(s.K.scen=="R")|s.K.scen.str.startswith("W")];g=fit(Y,pw(Y));O.setdefault(("one-stage",a),[]).append(per(E,*interval(g,conformal(g,s.C,a),E)))
    print("fold",k,flush=True)
O={k:pd.concat(v).sort_index() for k,v in O.items()};pickle.dump(O,open("proj/results/v4/uncert.pkl","wb"))
cl=lambda a:np.digitize(a,[5,15,30]);R=[]
for (m,a),q in O.items():
    for sc in sorted(set(q.index.get_level_values(0))):
        o=summ(q,sc,500);z=q.loc[sc];c=cl(z.ahi.values);R.append(dict(method=m,level=1-a,scenario=sc,n=len(z),**{f"{x}{t}":v for x in("cov","width","miss","rep","fp") for t,v in zip(("","_lo","_hi"),o[x])},**{f"cov_class{j}":z["cov"].astype(float)[c==j].mean() for j in range(4)}))
R=pd.DataFrame(R);R.to_csv("proj/results/v4/uncertainty_methods.csv",index=False)
W=R[(R.level==.9)&R.scenario.str.startswith("W")].groupby("method").agg(lo=("cov","min"),hi=("cov","max"),mean=("cov","mean"),width=("width","mean"));W["gap"]=[abs(R[(R.level==.9)&R.scenario.str.startswith("W")&(R.method==m)]["cov"]-.9).mean() for m in W.index];print(W.round(3))
print(R[(R.level==.9)&R.scenario.isin([FULL,"W:A+E+C","R","M"])][["method","scenario","cov","width","miss","rep","fp","cov_class0","cov_class1","cov_class2","cov_class3"]].round(3).to_string())
