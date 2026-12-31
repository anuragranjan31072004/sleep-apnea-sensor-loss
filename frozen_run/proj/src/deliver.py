"""Builds the summary CSV files in docs/ from the stored result files. Run after arch_eval.py."""
import pandas as pd,os
V="proj/results/v4/";D="proj/docs/"
F=pd.read_csv(V+"FINAL_RESULTS_metrics.csv");F["status"]=F.site.map(lambda s:"out of fold" if "Boston" in s else "external");F.round(4).to_csv(D+"FINAL_RESULTS.csv",index=False)
C=[]
for f,w in(("uncertainty_methods.csv","Boston, interval methods"),("robust.csv","Boston, robust level (level 0.90)")):
    x=pd.read_csv(V+f);x.insert(0,"analysis",w);C.append(x)
pd.concat(C).round(4).to_csv(D+"CALIBRATION_RESULTS.csv",index=False)
A=[]
if os.path.exists(V+"architectures.csv"):
    x=pd.read_csv(V+"architectures.csv").rename(columns=dict(design="variant",d_MAE="diff_MAE_vs_used",lo="diff_lo",hi="diff_hi"));x.insert(0,"ablation","network design (390 training, 390 test patients)");A.append(x)
A.append(pd.DataFrame([dict(ablation="training patients",variant=str(n),scenario=s,n=390,MAE=m) for s,v in(("none",(2.99,2.80,2.67,2.49)),("SpO2 lost",(5.82,5.52,5.25,4.92))) for n,m in zip((97,195,390,779),v)]+[dict(ablation="training without sensor loss",variant=a,scenario=s,n=390,MAE=m) for a,s,m in(("never saw a loss","none",2.59),("never saw a loss","SpO2 lost",13.7),("trained with loss","none",2.67),("trained with loss","SpO2 lost",5.25))]))
x=pd.read_csv(V+"adaptation.csv").groupby(["site","unscored","method","scenario"])[["cov","width","rep","miss","bias"]].mean().reset_index();x.insert(0,"ablation","local nights and safeguard");A.append(x.rename(columns=dict(method="variant")))
x=pd.read_csv(V+"faults.csv");x.insert(0,"ablation","quality check");x["variant"]=x["mode"]+" | "+x.interval;A.append(x.rename(columns=dict(fault="scenario")).drop(columns=["mode","interval"]))
pd.concat(A).round(4).to_csv(D+"ABLATION_RESULTS.csv",index=False)
for f in("FINAL_RESULTS","CALIBRATION_RESULTS","ABLATION_RESULTS"):print(f,pd.read_csv(D+f+".csv").shape)
