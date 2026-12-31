"""Numerical checks of the mathematics (known truth, 400,000 simulated patients) and of its use on the real estimates."""
import numpy as np,pandas as pd,sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"]
from scipy.stats import norm;from scipy import integrate
r=np.random.default_rng(1);N=400000
print("== 1. slope of the best estimate on the truth equals R2 (gamma severity, noisy signals)")
A=r.gamma(1.6,11.6,N);x1=np.sqrt(A)+r.normal(0,.6,N);x2=np.sqrt(A)+r.normal(0,1.2,N);x3=np.sqrt(A)+r.normal(0,2.5,N)
def ce(X,A,b=60):                       # conditional mean by fine binning of a sufficient statistic
    q=np.quantile(X,np.linspace(0,1,b*20+1));i=np.clip(np.searchsorted(q,X)-1,0,b*20-1);m=np.bincount(i,A,b*20)/np.maximum(np.bincount(i,minlength=b*20),1);return m[i]
w=np.array([1/.36,1/1.44,1/6.25]);full=(x1*w[0]+x2*w[1]+x3*w[2])/w.sum();E={"all":ce(full,A),"2,3":ce((x2*w[1]+x3*w[2])/(w[1]+w[2]),A),"3":ce(x3,A)}
for k,e in E.items(): print(k,"slope %.4f R2 %.4f VarE/VarA %.4f"%(np.polyfit(A,e,1)[0],np.corrcoef(A,e)[0,1]**2,e.var()/A.var()),"mean error by class",np.round([(e-A)[(A>=a)&(A<b)].mean() for a,b in((0,5),(5,15),(15,30),(30,999))],2))
print("== 2. general slope: rho * SD ratio = R2 * k, k = regression slope of truth on estimate (any estimator)")
for nm,e in(("best",E["3"]),("over-shrunk",.5*E["3"]+9),("stretched",1.6*E["3"]-11)): b=np.polyfit(A,e,1)[0];k=np.polyfit(e,A,1)[0];R=np.corrcoef(A,e)[0,1]**2;print(nm,"slope %.4f  R2/k %.4f  k %.3f"%(b,R/k,k))
print("== 3. decomposition: correlation of the two parts")
F,M_=E["all"],E["3"];print("calibrated: corr %.4f, var sum %.3f vs %.3f"%(np.corrcoef(A-F,F-M_)[0,1],(A-M_).var(),(A-F).var()+(F-M_).var()));G=1.25*F-2
print("full estimate stretched by 1.25 (new clinic): corr %.4f, var sum %.3f vs %.3f"%(np.corrcoef(A-G,G-M_)[0,1],(A-M_).var(),(A-G).var()+(G-M_).var()))
print("== 4. chance that a severe patient falls below a cut-off, Gaussian model, and Cantelli bound")
def pund(a,c,R,mu,s): m=mu+R*(a-mu);sd=s*np.sqrt(R*(1-R));return norm.cdf((c-m)/sd)
mu,s=20.,12.;a=r.normal(mu,s,N)
for R in(.93,.74,.38):
    e=mu+R*(a-mu)+r.normal(0,s*np.sqrt(R*(1-R)),N)
    for lo_,c in((30,30),(30,15)):
        q=a>=lo_;num=(e[q]<c).mean();f=lambda x:norm.pdf(x,mu,s)*pund(x,c,R,mu,s);th=integrate.quad(f,lo_,mu+10*s)[0]/norm.sf(lo_,mu,s);print("R2 %.2f true>=%d estimate<%d: simulated %.4f formula %.4f; at A=35: %.4f"%(R,lo_,c,num,th,pund(35,c,R,mu,s)))
print("== 5. loss that depends on severity: compression changes, tower argument needs the loss pattern inside the information")
p=1/(1+np.exp(-(A-18)/6));lost=r.random(N)<p;ig=np.where(lost,E["3"],E["all"]);print("bias of the MCAR-trained reduced estimate among lost nights %.2f"%(E["3"]-A)[lost].mean(),"; among MCAR-lost %.2f"%(E["3"]-A)[r.random(N)<.5].mean())
q=lost;e2=np.empty(N);e2[q]=ce(x3[q],A[q]);e2[~q]=ce(full[~q],A[~q]);print("refitted with the loss pattern known: bias among lost %.3f; overall slope %.4f R2 %.4f"%((e2-A)[q].mean(),np.polyfit(A,e2,1)[0],np.corrcoef(A,e2)[0,1]**2))
print("== 6. real estimates: slope, R2, k for every sensor subset; bound on missed severe disease")
from eval3 import *;D=rd("mgh");P=[]
for s,z in D[D.scen.str.startswith("W:")].groupby("scen"):
    a,e=z.ahi.values,z.A0.values;b=np.polyfit(a,e,1)[0];R=np.corrcoef(a,e)[0,1]**2;k=np.polyfit(e,a,1)[0];sv=a>=30;res=e-np.polyval(np.polyfit(a,e,1),a);m_=np.polyval(np.polyfit(a,e,1),a[sv]);P.append(dict(sensors=s[2:],slope=b,R2=R,k=k,severe_below30=(e[sv]<30).mean(),severe_below15=(e[sv]<15).mean(),pred30=norm.cdf((30-m_)/res.std()).mean(),pred15=norm.cdf((15-m_)/res.std()).mean(),R30=norm.cdf((30-(a.mean()+R*(a[sv]-a.mean())))/(a.std()*np.sqrt(R*(1-R)))).mean()))
P=pd.DataFrame(P).sort_values("R2");P.to_csv("proj/results/v4/theory_subsets.csv",index=False);print(P.round(3).to_string(index=False));print("corr predicted vs observed share of severe patients graded below 30: from slope and residual %.3f, from R2 alone %.3f; mean abs gap %.3f / %.3f"%(np.corrcoef(P.pred30,P.severe_below30)[0,1],np.corrcoef(P.R30,P.severe_below30)[0,1],abs(P.pred30-P.severe_below30).mean(),abs(P.R30-P.severe_below30).mean()))
