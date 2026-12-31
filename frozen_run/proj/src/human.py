"""PSG-IPA: how far do 12 experts differ from each other, and where does the model fall?"""
import sys;sys.path.insert(0,"proj/src");import numpy as np,pandas as pd,glob
H=np.stack([np.load(p)["ahi12"] for p in sorted(glob.glob("proj/feat/ipa/*.npz"))]);c=np.digitize(H,[5,15,30])
def go(P=None):
    o={};i,j=np.triu_indices(12,1);o["pair_abs"]=abs(H[:,i]-H[:,j]).mean();o["pair_same_class"]=(c[:,i]==c[:,j]).mean();m=np.stack([np.median(np.delete(H,k,1),1) for k in range(12)],1);e=abs(H-m).mean(0);o["expert_vs_rest_abs"]=(e.mean(),e.min(),e.max());a=(c==np.digitize(m,[5,15,30])).mean(0);o["expert_vs_rest_class"]=(a.mean(),a.min(),a.max());o["range"]=(H.min(1).round(1),H.max(1).round(1));o["classes"]=[len(np.unique(x)) for x in c]
    if P is not None:
        M=np.median(H,1);o["model"]=P.round(1);o["median"]=M.round(1);o["model_vs_median_abs"]=abs(P-M).mean();o["model_vs_rest_abs"]=abs(P[:,None]-m).mean();o["model_vs_experts_abs"]=abs(P[:,None]-H).mean();o["model_same_class_median"]=(np.digitize(P,[5,15,30])==np.digitize(M,[5,15,30])).mean();o["model_same_class_experts"]=(np.digitize(P,[5,15,30])[:,None]==c).mean();o["inside_range"]=((P>=H.min(1))&(P<=H.max(1))).sum()
    return o
if __name__=="__main__":
    P=None
    if len(sys.argv)>1: d=pd.read_parquet(sys.argv[1]);d=d[d.scen=="W:S+A+E+C"].sort_values("id");P=(d.e/d.s).values
    for k,v in go(P).items():print(k,v)
