"""Mechanism-robust calibration. The conformal quantiles are computed separately for five loss mechanisms and the most cautious one is used, so the level holds for each of them and for every mixture. Tested on mechanisms left out of the calibration."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *
from decide import code,agg,LN,KEEP
D=rd("mgh");N=pd.read_parquet("proj/results/v4/mnar.parquet");N["A0"]=N.e/N.s;f_=D[D.scen==FULL].set_index("id").A0;N["AF"]=N.id.map(f_)
CAL=["R","MCAR","INT","MAR","MNAR-ev"];TEST=["S3-random","S3-most","S3-fewest","MNAR-sev","MNAR-qu","M","W:A+E+C","W:S+A+E+C","W:C"]
def qrob(s,C,al,gs):
    q=[lo.quant(s.base,s.ps,C[C.scen==g],al) for g in gs];return min(x[0] for x in q),max(x[1] for x in q)
NC=pd.read_parquet("proj/results/v4/mnar_cal.parquet");NC["A0"]=NC.e/NC.s;NC["AF"]=NC.id.map(rd("cal").pipe(lambda d:d[d.scen==FULL]).set_index("id").A0)
def setup(k):
    """fit on the fit part, return the calibration part for the quantiles"""
    s=Src(KD(k));n=N if k==99 else NC[NC.fold==k];fi,qi=set(s.K.id),set(s.Q.id);X=n[n.id.isin(fi)&n.scen.isin(["MCAR","INT","MAR","MNAR-ev"])];K=s.K
    s.ps2=lo.fit_loss(pd.concat([K,X]),np.r_[mixw(K),np.full(len(X),mixw(K).mean()*1.5)]);return s,pd.concat([s.Q,n[n.id.isin(qi)]],ignore_index=True)
def rint(s,C,E,al,gs=CAL):
    t=s.ps;s.ps=s.ps2;q=qrob(s,C,al,gs);o=lo.interval(s.base,s.ps2,q,E);s.ps=t;return o
def risk(s,C,a,g): z=C[(C.scen==g)&(C.ahi>=15)];l,h,m=rint(s,C,z,a);n=z.id.nunique();return n/(n+1)*agg(z,code(m,h)).miss.mean()+1/(n+1)
if __name__=="__main__":
    O={};LV=[]
    for k in range(5):
        s,C=setup(k);E=pd.concat([D[D.fold==k],N[N.fold==k]],ignore_index=True);E=E[E.scen.isin(CAL+TEST+["W:S+E+C","W:S+A+C","W:S+A+E"])]
        O.setdefault("two-part",[]).append(per(E,*s.two(E,.1)));O.setdefault("robust",[]).append(per(E,*rint(s,C,E,.1)))
        for g in CAL[1:]:                       # leave one calibration mechanism out and test on it
            O.setdefault("robust, unseen "+g,[]).append(per(E[E.scen==g],*rint(s,C,E[E.scen==g],.1,[x for x in CAL if x!=g])))
        a=next((a for a in(.3,.25,.2,.17,.13,.1,.07,.05,.03,.02,.01,.005) if max(risk(s,C,a,g) for g in CAL)<=.01),.005);LV.append(a);O.setdefault("robust, 1% risk",[]).append(per(E,*rint(s,C,E,a)))
        a=next((a for a in(.3,.25,.2,.17,.13,.1,.07,.05,.03,.02,.01,.005) if max(risk(s,C,a,g) for g in CAL)<=.02),.005);LV.append(a);O.setdefault("robust, 2% risk",[]).append(per(E,*rint(s,C,E,a)))
    O={k:pd.concat(v).sort_index() for k,v in O.items()};pickle.dump(O,open("proj/results/v4/robust.pkl","wb"));print("levels chosen",LV);cl=lambda a:np.digitize(a,[5,15,30]);R=[]
    for m,q in O.items():
        for z in sorted(set(q.index.get_level_values(0))): o=summ(q,z,1000);g=q.loc[z];c=cl(g.ahi.values);R.append(dict(method=m,scenario=z,**{f"{x}{t}":v for x in("cov","width","miss","rep") for t,v in zip(("","_lo","_hi"),o[x])},miss_severe=g.miss.astype(float)[g.ahi>=30].mean(),**{f"cov{j}":g["cov"].astype(float)[c==j].mean() for j in range(4)}))
    R=pd.DataFrame(R);R.to_csv("proj/results/v4/robust.csv",index=False);print(R[["method","scenario","cov","cov_lo","cov_hi","width","miss","rep","miss_severe","cov0","cov1","cov2","cov3"]].round(3).to_string(index=False))
    for z in("R","M","MNAR-ev","S3-most","W:A+E+C"): print(z,"robust - two-part: coverage",np.round(100*np.array(diff(O["robust"],O["two-part"],z,"cov")),1),"missed",np.round(100*np.array(diff(O["robust"],O["two-part"],z,"miss",1)),1),"repeat",np.round(100*np.array(diff(O["robust"],O["two-part"],z,"rep")),1))
