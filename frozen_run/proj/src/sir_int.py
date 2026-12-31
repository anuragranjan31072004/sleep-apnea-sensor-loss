"""Out-of-fold 90% intervals and exceedance probabilities of every method for every Boston patient and loss pattern (input of the v5 analyses)."""
import sys;sys.path.insert(0,"proj/src");from robust import *
from night import pw
O=[]
for k in range(5):
    s,C=setup(k);K=D[D.fold!=k];E=pd.concat([D[D.fold==k],N[N.fold==k]],ignore_index=True);Z=E[["id","fold","scen","rep","ahi","tst","trt","A0","l0","l1","l2","l3"]].copy()
    for n,x in(("two",s.two(E)),("str",rint(s,C,E,.1)),("ign",s.ign(E))):Z[n+"_l"],Z[n+"_h"],Z[n+"_m"]=x
    T=K[(K.scen=="R")|K.scen.str.startswith("W")];g=fit(T,pw(T));Z["one_l"],Z["one_h"],Z["one_m"]=interval(g,conformal(g,s.C,.1),E)
    # predictive distribution of the two-part model: P(AHI >= t)
    m0,s0=lo.musd(s.base,s.ps,s.C);r=(np.sqrt(s.C.ahi.values)-m0)/s0;w=pw(s.C);o=np.argsort(r);c=np.cumsum(w[o])/w.sum();qs=np.interp(np.linspace(.0025,.9975,200),c,r[o]);m,sg=lo.musd(s.base,s.ps,E)
    for t in(5,15,30):Z[f"p{t}"]=((m[:,None]+sg[:,None]*qs)>=np.sqrt(t)).mean(1)
    O.append(Z);print("fold",k,flush=True)
pd.concat(O,ignore_index=True).to_parquet("proj/results/v5/boston_int.parquet")
