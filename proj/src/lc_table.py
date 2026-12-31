"""Learning curve and the value of training with sensor loss (folds 1 and 2, one network each)."""
import pandas as pd,numpy as np
D=pd.read_parquet("proj/results/learncurve.parquet");cl=lambda x:np.digitize(x,[5,15,30]);D["e"]=abs(D.A0-D.ahi);D["k"]=(cl(D.A0)==cl(D.ahi)).astype(float);M=D.groupby(["meth","scen","id"])[["e","k"]].mean()
print("patients",D.id.nunique());ix=lambda n:np.random.default_rng(7).integers(0,n,(2000,n));b=lambda v:(v.mean(),*np.percentile(v[ix(len(v))].mean(1),[2.5,97.5]))
for s in("W:S+A+E+C","W:A+E+C","R"):
    for m in("97","195","390","779","390, no loss in training"): z=M.loc[m,s];print(s,m,"MAE",np.round(b(z.e.values),2),"acc",np.round(100*np.array(b(z.k.values)),1))
    for a,c in(("779","390"),("390","195"),("390","390, no loss in training")): print("  diff",a,"-",c,"MAE",np.round(b(M.loc[a,s].e.values-M.loc[c,s].e.values),2),"acc",np.round(100*np.array(b(M.loc[a,s].k.values-M.loc[c,s].k.values)),1))
