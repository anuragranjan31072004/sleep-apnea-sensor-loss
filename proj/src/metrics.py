"""Full performance metrics for the 974 patients (calibrated estimate) with patient bootstrap; equivalents for Dublin."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *;from scipy import stats
P=pickle.load(open("proj/results/eval3_mgh_1-2.pkl","rb"))["pt"];cl=lambda x:np.digitize(x,[5,15,30])
def M(a,e):
    c,k=cl(a),cl(e);C=np.zeros((4,4));np.add.at(C,(c,k),1);n=C.sum();rec=np.diag(C)/np.maximum(C.sum(1),1);pr=np.diag(C)/np.maximum(C.sum(0),1);sp=[(n-C[i].sum()-C[:,i].sum()+C[i,i])/max(n-C[i].sum(),1) for i in range(4)];f1=2*rec*pr/np.maximum(rec+pr,1e-9);d=e-a;pe=(C.sum(0)*C.sum(1)).sum()/n**2;W=(np.subtract.outer(range(4),range(4))**2);b=np.polyfit(e,a,1);s=np.polyfit(a,e,1)
    return dict(MAE=abs(d).mean(),RMSE=np.sqrt((d*d).mean()),MedAE=np.median(abs(d)),R2_corr=np.corrcoef(a,e)[0,1]**2,R2_det=1-(d*d).sum()/((a-a.mean())**2).sum(),Pearson=np.corrcoef(a,e)[0,1],Spearman=stats.spearmanr(a,e)[0],cal_slope=b[0],cal_intercept=b[1],slope_on_ref=s[0],bias=d.mean(),LoA_low=d.mean()-1.96*d.std(ddof=1),LoA_high=d.mean()+1.96*d.std(ddof=1),accuracy=np.trace(C)/n,macro_precision=pr.mean(),macro_recall=rec.mean(),macro_F1=f1.mean(),kappa=(np.trace(C)/n-pe)/(1-pe),kappa_quadratic=1-(W*C).sum()/(W*np.outer(C.sum(1),C.sum(0))/n).sum(),within_one=(abs(c-k)<=1).mean(),**{f"sens_{x}":v for x,v in zip(("normal","mild","moderate","severe"),rec)},**{f"spec_{x}":v for x,v in zip(("normal","mild","moderate","severe"),sp)},ge15_graded_lower=(k[c>=2]<2).mean(),severe_graded_below30=(k[c==3]<3).mean(),severe_graded_below15=(k[c==3]<2).mean(),severe_graded_normal=(k[c==3]==0).mean()),C
SC=dict(none=FULL,**{"SpO2 lost":"W:A+E+C","airflow lost":"W:S+E+C","effort lost":"W:S+A+C","ECG lost":"W:S+A+E","only ECG":"W:C","random times":"R","real dropout":"M"});R=[];CM={}
for nm,s in SC.items():
    z=P[P.scen==s];rp=sorted(z.rep.unique());A=[z[z.rep==q].sort_values("id") for q in rp];n=len(A[0]);m=pd.DataFrame([M(q.ahi.values,q.pt.values)[0] for q in A]).mean();CM[nm]=np.mean([M(q.ahi.values,q.pt.values)[1] for q in A],0);r=np.random.default_rng(7);B=[]
    for _ in range(300): i=r.integers(0,n,n);B.append(pd.DataFrame([M(q.ahi.values[i],q.pt.values[i])[0] for q in A[:3]]).mean())
    B=pd.DataFrame(B)
    for k in m.index:R.append(dict(site="Boston 5-fold",patients=n,loss=nm,draws=len(A),metric=k,value=m[k],lo=B[k].quantile(.025),hi=B[k].quantile(.975)))
U=rd("ucd")
for nm,s in(("none",FULL),("SpO2 lost","W:A+E+C"),("random times","R")):
    z=U[U.scen==s];A=[q.sort_values("id") for _,q in z.groupby("rep")];n=len(A[0]);m=pd.DataFrame([M(q.ahi.values,q.A0.values)[0] for q in A]).mean();r=np.random.default_rng(7);B=pd.DataFrame([M(A[0].ahi.values[i],A[0].A0.values[i])[0] for i in(r.integers(0,n,n) for _ in range(1000))])
    for k in m.index:R.append(dict(site="Dublin (uncalibrated)",patients=n,loss=nm,draws=len(A),metric=k,value=m[k],lo=B[k].quantile(.025),hi=B[k].quantile(.975)))
R=pd.DataFrame(R);R.to_csv("proj/results/v4/FINAL_RESULTS_metrics.csv",index=False);pickle.dump(CM,open("proj/results/v4/confusion.pkl","wb"));print(R[R.site.str.startswith("B")].pivot(index="metric",columns="loss",values="value").round(3).to_string());print(R[R.site.str.startswith("D")].pivot(index="metric",columns="loss",values="value").round(3).to_string());print(CM["none"],CM["SpO2 lost"])
