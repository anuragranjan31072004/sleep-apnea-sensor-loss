"""Label-free local calibration of the loss part of the error.
Error of a reduced estimate = (complete estimate - reduced estimate) + (reference - complete estimate).
The first part can be measured at any clinic by hiding sensors on its own complete, unscored nights."""
import numpy as np
from scipy.optimize import minimize
from night import L,wq,pw
def des(d):
    u=np.sqrt(np.maximum(d.A0.values,0)); l=d[L].values; j=l[:,0]*l[:,1]
    M=np.c_[l,l*u[:,None],j,j*u]                                    # shift: zero when nothing is lost
    Z=np.c_[np.ones(len(d)),l,j,l[:,0]*l[:,2],l[:,1]*l[:,2],j*l[:,2]]
    return u,M,Z
def fit_loss(d,w,prior=None,ridge=3.):
    """sqrt(complete estimate) ~ N(u + M b, exp(2 Z c)) on nights with something lost; no reference used"""
    d=d.assign(w=w); d=d[d[L].sum(axis=1)>0]; u,M,Z=des(d); y=np.sqrt(d.AF.values)-u; k=M.shape[1]; w=d.w.values; w=w/w.sum()*d.id.nunique()
    p0=np.r_[np.zeros(k),-1.5,np.zeros(Z.shape[1]-1)] if prior is None else prior; rg=np.full(len(p0),ridge)
    if prior is None: rg[k]=0
    def f(p):
        s=np.clip(Z@p[k:],-4,3); r=(y-M@p[:k])*np.exp(-s); g=np.r_[-(M*(w*r*np.exp(-s))[:,None]).sum(0),(Z*(w*(1-r*r))[:,None]).sum(0)]
        return (w*(s+.5*r*r)).sum()+.5*(rg*(p-p0)**2).sum(),g+rg*(p-p0)
    return minimize(f,p0,jac=True,method="L-BFGS-B").x
def fit_base(d):
    """reference against the complete estimate, scored nights without loss: sqrt(A) ~ N(a+b u, s2)"""
    u=np.sqrt(d.A0.values); y=np.sqrt(d.ahi.values); b,a=np.polyfit(u,y,1); return a,b,(y-a-b*u).std(ddof=2)
def musd(base,p,d):
    u,M,Z=des(d); k=M.shape[1]; any_=d[L].sum(axis=1).values>0
    m=u+M@p[:k]; sl=np.where(any_,np.exp(np.clip(Z@p[k:],-4,3)),0); a,b,s=base
    return a+b*np.maximum(m,0),np.sqrt(s*s+(b*sl)**2)
def quant(base,p,d,alpha=.1):
    m,s=musd(base,p,d); r=(np.sqrt(d.ahi.values)-m)/s; w=pw(d); return -wq(-r,w,1-alpha/2),wq(r,w,1-alpha/2)
def interval(base,p,q,d):
    m,s=musd(base,p,d); return np.maximum(m+q[0]*s,0)**2,np.maximum(m+q[1]*s,0)**2,np.maximum(m,0)**2
def fit_base_local(src,loc,prior_nights=10.):
    """source nights together count as `prior_nights` local nights; every scored complete local night counts as one"""
    u=np.sqrt(np.r_[src.A0.values,loc.A0.values]);y=np.sqrt(np.r_[src.ahi.values,loc.ahi.values]);w=np.r_[np.full(len(src),prior_nights/len(src)),np.ones(len(loc))]
    X=np.c_[np.ones(len(u)),u];c=np.linalg.solve((X*w[:,None]).T@X,(X*w[:,None]).T@y);r=y-X@c;return c[0],c[1],np.sqrt((w*r*r).sum()/w.sum())
