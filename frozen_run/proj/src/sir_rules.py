"""Decision rules at 5, 15 and 30 events/h: sensitivity, specificity, over- and underdiagnosis, repeats, cost."""
import numpy as np,pandas as pd,sys
Z=pd.read_parquet("proj/results/v5/boston_int.parquet");NM={"W:S+A+E+C":"none","W:A+E+C":"SpO2 lost","R":"random","M":"real","MNAR-ev":"3h most events","S3-most":"SpO2 3h most"}
def rules(Z,t):
    a=Z.A0.values;h4=np.minimum(1-Z.l0,1-Z.l1)*Z.trt>=4;asym=lambda n:np.where(Z[n+"_m"]>=t,1,np.where(Z[n+"_h"]<t,0,2));con=lambda n:np.where(Z[n+"_l"]>=t,1,np.where(Z[n+"_h"]<t,0,2));p=Z[f"p{t}"].values
    return {"always report":(a>=t).astype(int),"four-hour rule":np.where(h4,(a>=t).astype(int),2),"plain interval, asymmetric":asym("ign"),"one-stage, asymmetric":asym("one"),"two-part, asymmetric":asym("two"),"two-part, conservative":con("two"),"stricter, asymmetric":asym("str"),"stricter, conservative":con("str"),"probability 0.9":np.where(p>=.9,1,np.where(p<=.1,0,2)),"probability 0.95/0.5":np.where(p>=.5,1,np.where(p<=.05,0,2))}
if __name__=="__main__":
    R=[]
    for sc,nm in NM.items():
        z=Z[Z.scen==sc]
        for t in(5,15,30):
            for n,c in rules(z,t).items():
                g=pd.DataFrame(dict(id=z.id.values,ahi=z.ahi.values,miss=c==0,rep=c==2,hi=c==1)).groupby("id").mean();p=(g.ahi>=t).values;x=g[["miss","rep","hi"]].values.astype(float);N=len(g);ix=np.vstack([np.arange(N),np.random.default_rng(7).integers(0,N,(1000,N))]);P=p[ix]
                f=lambda j,w:(x[ix,j]*w).sum(1)/w.sum(1);tp,fn,fp,tn=[(x[ix,j]*w).sum(1) for j,w in((2,P),(0,P),(2,~P),(0,~P))]
                o=dict(loss=nm,cut=t,rule=n);
                for k,v in dict(under=f(0,P),over=f(2,~P),sens=f(2,P),spec=f(0,~P),repeat=f(1,np.ones_like(P)),ppv=tp/(tp+fp),npv=tn/(tn+fn)).items():o[k]=100*v[0];o[k+"_lo"],o[k+"_hi"]=100*np.nanpercentile(v[1:],[2.5,97.5])
                R.append(o)
    R=pd.DataFrame(R);R.to_csv("proj/results/v5/rules.csv",index=False)
    for t in(5,15,30):print("CUT",t);print(R[(R.cut==t)&R.loss.isin(["none","random","SpO2 lost","real"])].pivot(index="rule",columns="loss",values=["under","over","repeat"]).round(1).to_string())
    print(R[(R.cut==15)&(R.loss=="random")][["rule","sens","spec","ppv","npv","under","over","repeat"]].round(1).to_string())
