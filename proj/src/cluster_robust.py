"""Audit of real-dropout results (only 42 monitored patients supplied the 73 loss windows): resample sleep patients and monitored patients together. Also the source half-overlap and the leak through whole-night filters."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *;from robust import setup,rint,D as DD,N as NN_
from cvpred import MI,MW
D=rd("mgh");O={}
def who(nm):                                    # repeats the draws of cvpred.mimic
    r=np.random.default_rng([ord(c) for c in nm]+[44]);o=[]
    for k in range(5): i=r.integers(len(MW));j=r.choice(np.where(MI!=MI[i])[0]);o.append((MI[i],MI[j]))
    return o
R=[]
for k in range(5):
    s,C_=setup(k);E=D[(D.fold==k)&(D.scen=="M")];l,h,m=rint(s,C_,E,.1);A=E.A0.values;R.append(pd.DataFrame(dict(id=E.id,rep=E.rep,ahi=E.ahi,cov=(l<=E.ahi)&(E.ahi<=h),c=np.where(m>=15,1,np.where(h<15,0,2)),c4=r4(E,A))))
R=pd.concat(R);W={i:who(i) for i in R.id.unique()};R["m1"]=[W[i][k][0] for i,k in zip(R.id,R.rep)];R["m2"]=[W[i][k][1] for i,k in zip(R.id,R.rep)];print("monitored patients in use",len(set(R.m1)|set(R.m2)))
ids=np.array(sorted(R.id.unique()));mons=np.array(sorted(set(R.m1)|set(R.m2)));ii=R.id.map({v:i for i,v in enumerate(ids)}).values;a1=R.m1.map({v:i for i,v in enumerate(mons)}).values;a2=R.m2.map({v:i for i,v in enumerate(mons)}).values;r=np.random.default_rng(7);B=[]
def st(w):
    p=(R.ahi.values>=15)*w;f=lambda v,q:(v*q).sum()/q.sum();return [f(R["cov"].values,w),f(R.c.values==0,p),f(R.c.values==2,w),f(R.c4.values==0,p),f(R.c4.values==2,w),f(R.c.values==0,p)-f(R.c4.values==0,p),f(R.c.values==2,w)-f(R.c4.values==2,w)]
p0=st(np.ones(len(R)))
for _ in range(2000):
    w=np.bincount(r.integers(0,len(ids),len(ids)),minlength=len(ids))[ii]*np.bincount(r.integers(0,len(mons),len(mons)),minlength=len(mons))[a1]*np.bincount(r.integers(0,len(mons),len(mons)),minlength=len(mons))[a2];B.append(st(w.astype(float)))
B=np.array(B);[print(n,"%.1f [%.1f, %.1f]"%(100*p0[i],*100*np.percentile(B[:,i],[2.5,97.5]))) for i,n in enumerate(("coverage","missed","repeat","missed 4h","repeat 4h","missed diff","repeat diff"))]
