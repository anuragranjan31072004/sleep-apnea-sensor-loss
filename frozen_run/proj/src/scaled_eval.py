"""Scaling audit, evaluation. Same seed, folds and loss patterns; scaling from 480 patients (used) against scaling from the training patients of each fold.
usage: scaled_eval.py predict | compare"""
import sys;sys.path.insert(0,"proj/src");import pandas as pd,numpy as np
if sys.argv[1]=="predict":
    import cvpred as c;from cvpred import *;torch.set_num_threads(1);w=int(sys.argv[2]);ks=[int(x) for x in sys.argv[3]];ps,f=folds();R=[]
    for k in ks:
        q=np.load(f"proj/results/v6/norm{k}.npz");n=Net2();n.load_state_dict(torch.load(f"proj/models/cvs{k}_1.pt"));n.eval()
        for p in [p for p,g in zip(ps,f) if g==k]:
            l=night(p,q["mu"],q["sd"]);m=len(l[0]);R+=rows(l,scen(m,l[6],10)+mimic(m,l[6]),[n],fold=k)
        print(k,flush=True)
    pd.DataFrame(R).to_parquet(f"proj/results/v6/part{w}.parquet")
else:
    from eval3 import *;import json
    X={"used":af(pd.read_parquet("proj/results/cvn_mgh_1.parquet")),"fold":af(pd.concat([pd.read_parquet(f"proj/results/v6/part{w}.parquet") for w in(0,1,2)],ignore_index=True))};O={};A={};cl=lambda a:np.digitize(a,[5,15,30])
    for n,D in X.items():
        O[n]=pd.concat([per(D[D.fold==k],*Src(D[D.fold!=k]).two(D[D.fold==k])) for k in range(5)]).sort_index();h=np.minimum(1-D.l0,1-D.l1)
        E=D.assign(ae=abs(D.A0-D.ahi),bias=D.A0-D.ahi,ok=cl(D.A0)==cl(D.ahi)).groupby(["scen","id"])[["ahi","A0","ae","bias","ok"]].mean();A[n]=E
    S=json.load(open("proj/results/split.json"))["split"];tr={p.split("/")[-1][:-4] for p in S["train"]};r=np.random.default_rng(7);T=[]
    ci=lambda d,w:np.percentile([(d[i]*w[i]).sum()/w[i].sum() for i in r.integers(0,len(d),(2000,len(d)))],[2.5,97.5])
    for s,nm in((FULL,"none lost"),("W:A+E+C","SpO2 lost"),("W:S+E+C","airflow lost"),("W:S+A+C","effort lost"),("W:C","ECG only"),("R","random")):
        a,b=A["used"].loc[s],A["fold"].loc[s];p=(a.ahi>=15).values.astype(float);sv=(a.ahi>=30).values.astype(float);o=np.ones(len(a));assert (a.index==b.index).all();u,v=O["used"].loc[s],O["fold"].loc[s];L=dict(loss=nm,n=len(a),R2_used=np.corrcoef(a.ahi,a.A0)[0,1]**2,R2_fold=np.corrcoef(b.ahi,b.A0)[0,1]**2)
        for c,x,y,w,z in(("MAE",a.ae,b.ae,o,1),("accuracy",a.ok,b.ok,o,100),("severe bias",a.bias,b.bias,sv,1),("coverage",u["cov"],v["cov"],o,100),("width",u.width,v.width,o,1),("missed",u.miss,v.miss,p,100),("overcalled",u.fp,v.fp,1-p,100),("repeated",u.rep,v.rep,o,100)):
            x,y=z*x.values.astype(float),z*y.values.astype(float);q=ci(y-x,w);L.update({c+"_used":(x*w).sum()/w.sum(),c+"_fold":(y*w).sum()/w.sum(),c+"_diff":((y-x)*w).sum()/w.sum(),c+"_lo":q[0],c+"_hi":q[1]})
        T.append(L);k=a.index.isin(tr);print(nm,"used scaling: MAE in the 480",round(a.ae[k].mean(),2),"in the other",round(a.ae[~k].mean(),2),"| fold scaling",round(b.ae[k].mean(),2),round(b.ae[~k].mean(),2),"| mean abs change of the estimate",round(abs(a.A0-b.A0).mean(),2))
    T=pd.DataFrame(T);T.to_csv("proj/results/v6/scaled.csv",index=False);print(T.set_index("loss").T.round(2).to_string())
    # benchmark: how far two seeds with the same scaling lie apart
    if len(sys.argv)>2:pass
