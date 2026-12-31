"""Scorer variability with one patient left out at a time, and intervals that respect clustering by patient and by scorer.
Patients (5) and scorers (12) are resampled together; both sessions of a chosen patient-scorer cell stay together."""
import sys;sys.path.insert(0,"proj/src");import numpy as np,pandas as pd
H=np.load("proj/results/v5/ipa_two_sessions.npy");cl=lambda x:np.digitize(x,[5,15,30]);c=cl(H);I,J=np.triu_indices(12,1)
def pair(c,H,p,s):
    """mean over pairs of positions holding different scorers"""
    a=np.array(s);i,j=I,J;k=a[i]!=a[j];i,j=a[i][k],a[j][k];g=lambda X,f:[np.mean([f(X[t][q][i],X[t][q][j]).mean() for q in p]) for t in(0,1)];e=lambda x,y:x==y;d=lambda x,y:abs(x-y)
    m,z=g(c,e);return [m,z,np.mean([(c[0][q][a]==c[1][q][a]).mean() for q in p]),*g(H,d),np.mean([((H[0][q][i]>=15)==(H[0][q][j]>=15)).mean()/2+((H[1][q][i]>=15)==(H[1][q][j]>=15)).mean()/2 for q in p])]
def comp(q):
    v=[];n=q.shape[1]
    for a in range(2):
        d=q[a]-q[a].mean(1,keepdims=True);s=d.mean(0);vr=((d-s)**2).sum()/((n-1)*11);v.append((max(s.var(ddof=1)-vr/n,0),vr))
    return np.mean(v,0)
Z=pd.read_parquet("proj/results/v5/boston_int.parquet");from sir_rules import rules
F=Z[Z.scen=="W:S+A+E+C"];A0=F.ahi.values;z=Z[Z.scen=="R"];R=rules(z,15);ids=z.id.values;u,iv=np.unique(ids,return_inverse=True);A=z.groupby("id").ahi.first().reindex(u).values
from scipy.stats import norm
def offs(r,n):
    """one personal offset per simulated scorer, evenly spread over the normal distribution to cut simulation noise"""
    return r.permutation(norm.ppf((np.arange(n)+.5)/n))
def sim(v,n,seed=7):
    r=np.random.default_rng(seed);o=[];g=[offs(r,n),offs(r,n)]
    for t in range(n):
        s=[np.maximum(np.sqrt(A0)+g[k][t]*np.sqrt(v[0])+r.normal(0,np.sqrt(v[1]),len(A0)),0)**2 for k in(0,1)];o.append(((cl(s[0])==cl(s[1])).mean(),((s[0]>=15)==(s[1]>=15)).mean()))
    return np.mean(o,0)
def rul(v,n,seed=8):
    r=np.random.default_rng(seed);o={};g=offs(r,n)
    for t in range(n):
        p=(np.maximum(np.sqrt(A)+g[t]*np.sqrt(v[0])+r.normal(0,np.sqrt(v[1]),len(A)),0)**2>=15)[iv]
        for m in("four-hour rule","two-part, asymmetric","two-part, conservative","stricter, asymmetric"):o.setdefault(m,[]).append(((R[m][p]==0).mean(),(R[m][~p]==1).mean()))
    return {m:100*np.mean(x,0) for m,x in o.items()}
q=np.sqrt(H);L=[]
for t in(None,0,1,2,3,4):
    p=[i for i in range(5) if i!=t];v=comp(q[:,p]);s=sim(v,400);w=rul(v,400);x=pair(c,H,p,range(12))
    L.append(dict(left_out="none" if t is None else f"patient {t+1}",median_ahi=np.nan if t is None else np.median(H[0][t]),same_manual=x[0],same_assisted=x[1],same_scorer=x[2],diff_manual=x[3],diff_assisted=x[4],side15=x[5],sd_scorer=np.sqrt(v[0]),sd_rest=np.sqrt(v[1]),sim_same=s[0],sim_side=s[1],**{f"{n} {k}":w[m][i] for m,n in(("four-hour rule","4h"),("two-part, asymmetric","two"),("two-part, conservative","cons"),("stricter, asymmetric","strict")) for i,k in((0,"missed"),(1,"over"))}))
L=pd.DataFrame(L);L.to_csv("proj/results/v6/scorers_lopo.csv",index=False);pd.set_option("display.width",250);print(L.T.to_string(float_format=lambda x:f"{x:.3f}"))
r=np.random.default_rng(11);B=[];BP=[];BS=[];V=[]
for b in range(4000):
    p=r.integers(0,5,5);s=r.integers(0,12,12);B.append(pair(c,H,p,s));BP.append(pair(c,H,p,range(12)));BS.append(pair(c,H,range(5),s))
    if b<400:v=comp(q[:,p][:,:,s]);w=rul(v,16,b);V.append((*sim(v,16,b),*[w[m][i] for m in("four-hour rule","two-part, asymmetric","two-part, conservative","stricter, asymmetric") for i in(0,1)]))
n=["same class manual","same class assisted","same scorer twice","abs diff manual","abs diff assisted","same side of 15"]
for i,k in enumerate(n):print(f"{k}: {np.mean(pair(c,H,range(5),range(12))[i]):.3f}  patient+scorer {np.percentile(np.array(B)[:,i],[2.5,97.5]).round(3)}  patient only {np.percentile(np.array(BP)[:,i],[2.5,97.5]).round(3)}  scorer only {np.percentile(np.array(BS)[:,i],[2.5,97.5]).round(3)}")
for i,k in enumerate(["sim same class","sim side of 15","4h missed","4h over","two missed","two over","cons missed","cons over","strict missed","strict over"]):print(k,np.percentile(np.array(V)[:,i],[2.5,97.5]).round(3))
V=np.array(V);print("share of resamples: two-part misses fewer than four-hour",(V[:,4]<V[:,2]).mean(),"stricter fewer than two-part",(V[:,8]<=V[:,4]).mean())
print("per patient, same class manual / assisted",[[round((c[t][i][I]==c[t][i][J]).mean(),2) for i in range(5)] for t in(0,1)])
