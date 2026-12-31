"""Exact Shapley values of the four sensors (all 16 subsets are run, so nothing is approximated) and TreeSHAP of the epoch features.
usage: shapley.py sensors SEEDS | features"""
import sys;sys.path.insert(0,"proj/src");import numpy as np,pandas as pd,itertools,math,pickle
G_="SAEC";NM=dict(S="SpO2",A="Airflow",E="Effort",C="Heart")
def shap4(v):
    """v: dict frozenset -> array; returns sensor -> array"""
    o={}
    for g in G_:
        r=[x for x in G_ if x!=g];o[g]=sum(math.factorial(k)*math.factorial(3-k)/24*(v[frozenset(c)|{g}]-v[frozenset(c)]) for k in range(4) for c in itertools.combinations(r,k))
    return o
if __name__=="__main__":
    if sys.argv[1]=="sensors":
        D=pd.read_parquet(f"proj/results/cvn_mgh_{sys.argv[2]}.parquet");D=D[D.scen.str.startswith("W")];D["A0"]=D.e/D.s;W=D.pivot(index="id",columns="scen",values="A0");a=D.drop_duplicates("id").set_index("id").ahi.loc[W.index].values;n=len(a);K={frozenset(c[2:].split("+")):W[c].values for c in W};K[frozenset()]=np.full(n,a.mean())   # no sensor: the average patient
        def val(ix): 
            b=a[ix];sv=lambda x:np.digitize(x,[5,15,30]);return {k:(1-((h[ix]-b)**2).mean()/b.var()) for k,h in K.items()},{k:(sv(h[ix])==sv(b)).mean() for k,h in K.items()}
        out={}
        r=np.random.default_rng(7);B=[np.arange(n)]+[r.integers(0,n,n) for _ in range(1000)];V=[val(i) for i in B]
        for j,nm in enumerate(("share of AHI variance explained","4-class accuracy")):
            S=[shap4(v[j]) for v in V];out[nm]={NM[g]:(S[0][g],*np.percentile([s[g] for s in S[1:]],[2.5,97.5])) for g in G_};print(nm,{k:np.round(v,3).tolist() for k,v in out[nm].items()},"sum",round(sum(S[0].values()),3),"full",round(V[0][j][frozenset(G_)],3))
        P=shap4(K);out["patient"]=pd.DataFrame({NM[g]:P[g] for g in G_},index=W.index).assign(ahi=a);c=np.digitize(a,[5,15,30]);print(out["patient"].groupby(c).mean().round(2));print("mean |phi|",out["patient"].iloc[:,:4].abs().mean().round(2).to_dict());pickle.dump(out,open("proj/results/shapley.pkl","wb"))
    else:
        import lightgbm as lgb,json;from common import *;from features import AN;S=json.load(open("proj/results/split.json"))["split"];m=lgb.Booster(model_file="proj/models/drop_ev.txt");r=np.random.default_rng(0);X=np.concatenate([(lambda d:d["X"][r.choice(len(d["y"]),40,False)])(load(p)) for p in S["calib"]+S["test"]]);C=m.predict(X,pred_contrib=True)[:,:-1]
        nm=[f"SpO2: {x}" for x in("lowest","mean","SD","deepest drop","mean drop","number of drops","time below 90","change")]+[f"Airflow: {x}" for x in AN]+[f"Chest: {x}" for x in AN]+[f"Abdomen: {x}" for x in AN]+["Chest-abdomen phase"]+[f"Heart: {x}" for x in("mean","SD","max","min","range","slow cycles","breathing amplitude","its SD","beat amplitude SD","median")]
        base=[];c=0
        for f in NF: base+=[c+i for _ in range(6) for i in range(f)];c+=f
        base=np.array(base);phi=np.stack([C[:,base==i].sum(1) for i in range(52)],1);T=pd.Series(abs(phi).mean(0),index=nm).sort_values(ascending=False);print(T.head(15).round(4));own=np.repeat(np.arange(4),NF);g=pd.Series([abs(phi[:,own==k].sum(1)).mean() for k in range(4)],index=list(NM.values()));print(g.round(3));pickle.dump(dict(top=T,group=g),open("proj/results/shap_features.pkl","wb"))
