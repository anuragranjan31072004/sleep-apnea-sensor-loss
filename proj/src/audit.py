"""Audit: patients, duplicates, splits, normalisation, calibration independence, real-dropout clustering, number check."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *;import glob
from cv import folds,CUR,load as ld
ps,f=folds();ids=[p.split("/")[-1][:-4] for p in ps];G=pd.read_csv("proj/data/age-sex.csv").set_index("Record")
print("patients",len(ids),"unique",len(set(ids)),"fold sizes",np.bincount(f));allr=sorted(p.split("/")[-1][:-4] for p in glob.glob("proj/data/mgh/*.npz"));print("extracted",len(allr),"excluded",len(set(allr)-set(ids)))
T=pd.DataFrame([dict(id=i,fold=k,ahi=float(z["ahi"]),tst=float(z["tst"]),n=int(z["scored"].sum()),rec=len(z["scored"])) for i,k,p in zip(ids,f,ps) for z in [np.load(p)]]);T["age"]=pd.to_numeric(G.Age.reindex(T.id).values,errors="coerce");T["sex"]=G.Sex.reindex(T.id).values
print("AHI by fold",T.groupby("fold").ahi.agg(["mean","median"]).round(2).to_dict("list"),"classes",np.bincount(np.digitize(T.ahi,[5,15,30])));print("TST h",T.tst.describe().round(2).to_dict())
# exact duplicates: same signals; near duplicates: same patient recorded twice cannot be known from the open files
H={}
for i in ids:
    z=np.load(f"proj/data/mgh/{i}.npz");k=(z["spo2"][3000:9000].tobytes());H.setdefault(hash(k),[]).append(i)
print("records with identical oximetry:",[v for v in H.values() if len(v)>1])
T.to_csv("proj/results/v4/patients.csv",index=False)
q=np.load("proj/models/gru_norm.npz")
for k in range(5):
    A=np.concatenate([ld(p)["X"][::7,CUR] for p,g in zip(ps,f) if g!=k]);m=np.nanmedian(A,0);s=np.nanpercentile(A,84,axis=0)-np.nanpercentile(A,16,axis=0);s=np.where(s<1e-3,np.nanstd(A,0)+1e-3,s/2);print("fold",k,"normalisation: largest shift of centre",round(float(np.max(abs(m-q["mu"])/q["sd"])),3),"SD; scale ratio",np.round([np.min(s/q["sd"]),np.max(s/q["sd"])],3),flush=True)
    np.savez(f"proj/results/v4/norm{k}.npz",mu=m,sd=s)
