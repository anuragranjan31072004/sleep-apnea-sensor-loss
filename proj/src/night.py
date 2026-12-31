"""Night-level severity report: point estimate, loss-aware interval, and report-or-repeat rule.
Fitted on the 94 tuning patients, conformalised on the 200 calibration patients. Never sees test data."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
L=["l0","l1","l2","l3"]
def design(d):
    u=np.sqrt(np.maximum(d.A0.values,0)); l=d[L].values
    M=np.c_[np.ones(len(d)),u,l,l*u[:,None],l[:,0]*l[:,1],l[:,0]*l[:,1]*u]
    Z=np.c_[np.ones(len(d)),l,l[:,0]*l[:,1],l[:,0]*l[:,2],l[:,1]*l[:,2],l[:,0]*l[:,1]*l[:,2]]
    return M,Z
def fit(d,w,lossaware=True,ridge=3.):
    M,Z=design(d); 
    if not lossaware: M=M[:,:2]; Z=Z[:,:1]
    y=np.sqrt(d.ahi.values); k=M.shape[1]; w=w/w.sum()*d.id.nunique()
    def f(p):
        m=M@p[:k]; s=Z@p[k:]; r=(y-m)*np.exp(-s); g=np.r_[-(M*(w*r*np.exp(-s))[:,None]).sum(0),(Z*(w*(1-r*r))[:,None]).sum(0)]
        reg=np.r_[np.zeros(2),np.ones(k-2),np.zeros(1),np.ones(Z.shape[1]-1)]; return (w*(s+.5*r*r)).sum()+.5*ridge*(reg*p*p).sum(), g+ridge*reg*p
    p0=np.zeros(k+Z.shape[1]); p0[1]=1; o=minimize(f,p0,jac=True,method="L-BFGS-B"); return dict(p=o.x,k=k,la=lossaware)
def musd(m,d):
    M,Z=design(d)
    if not m["la"]: M=M[:,:2]; Z=Z[:,:1]
    return M@m["p"][:m["k"]],np.exp(Z@m["p"][m["k"]:])
def wq(s,w,q):
    """weighted split-conformal quantile; each patient has total weight 1, plus one point mass at infinity"""
    o=np.argsort(s); c=np.cumsum(w[o])/(w.sum()+1); i=np.searchsorted(c,q); return s[o][i] if i<len(s) else np.inf
def pw(d): return 1/d.groupby("id").id.transform("size").values
def conformal(m,d,alpha=.1):
    mu,sd=musd(m,d); s=(np.sqrt(d.ahi.values)-mu)/sd; w=pw(d)
    return -wq(-s,w,1-alpha/2),wq(s,w,1-alpha/2)
def interval(m,q,d):
    mu,sd=musd(m,d); return np.maximum(mu+q[0]*sd,0)**2,np.maximum(mu+q[1]*sd,0)**2,np.maximum(mu,0)**2
