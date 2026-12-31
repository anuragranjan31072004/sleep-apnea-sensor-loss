"""Scorer variability: 12 experts x 5 patients x 2 sessions (manual; computer-assisted at least 4 months later), and what another scorer would do to the rules."""
import sys,re,itertools;sys.path.insert(0,"proj/src");import numpy as np,pandas as pd,urllib.request
B="https://physionet-open.s3.amazonaws.com/psg-ipa/1.0.0/Resp_events/Annotations/";cd=dict(W=0,N1=1,N2=2,N3=3,R=4);H=np.zeros((2,5,12))
for a,m in enumerate(("manual","semiauto")):
    for s in range(5):
        for r in range(12):
            L=[l.split(",") for l in urllib.request.urlopen(f"{B}{m}/SN{s+1}_Respiration_{m}_scorer{r+1}.txt",timeout=60).read().decode(errors="replace").splitlines()[1:]];st=[(float(l[2]),l[4].strip()) for l in L if "Sleep stage" in l[4]];ev=[(float(l[2]),float(l[3])) for l in L if re.search("apnea|hypopnea",l[4],re.I)];n=int(max(t for t,_ in st)//30)+1;S=np.full(n,-1)
            for t,z in st:
                k=z.split()[-1]
                if k in cd:S[int(t//30)]=cd[k]
            i=np.array([(t+d/2)//30 for t,d in ev],int);i=i[i<n];H[a,s,r]=(S[i]>0).sum()/((S>0).sum()/120)
np.save("proj/results/v5/ipa_two_sessions.npy",H);c=np.digitize(H,[5,15,30]);i,j=np.triu_indices(12,1);cl=lambda x:np.digitize(x,[5,15,30])
def icc(X):
    n,k=X.shape;g=X.mean();ms_p=k*((X.mean(1)-g)**2).sum()/(n-1);ms_s=n*((X.mean(0)-g)**2).sum()/(k-1);e=X-X.mean(1,keepdims=True)-X.mean(0,keepdims=True)+g;ms_e=(e**2).sum()/((n-1)*(k-1));return (ms_p-ms_e)/(ms_p+(k-1)*ms_e+k*(ms_s-ms_e)/n)
for a,m in enumerate(("manual","assisted")):print(m,"pairs",5*len(i),"same class",(c[a][:,i]==c[a][:,j]).mean().round(3),"mean abs diff",abs(H[a][:,i]-H[a][:,j]).mean().round(2),"same side of 15",((H[a][:,i]>=15)==(H[a][:,j]>=15)).mean().round(3),"ICC(A,1)",icc(H[a]).round(3),"range",[(round(x.min(),1),round(x.max(),1)) for x in H[a]])
print("same scorer twice: 60 pairs, same class",(c[0]==c[1]).mean().round(3),"mean abs diff",abs(H[0]-H[1]).mean().round(2),"bias",(H[1]-H[0]).mean().round(2))
# variance components on the sqrt scale from both sessions
q=np.sqrt(H);rng=np.random.default_rng(7)
def comp(q):
    v=[]
    for a in range(2):
        d=q[a]-q[a].mean(1,keepdims=True);s=d.mean(0);vr=((d-s)**2).sum()/((q.shape[1]-1)*(12-1));v.append((max(s.var(ddof=1)-vr/q.shape[1],0),vr))
    return np.mean(v,0)
Z=pd.read_parquet("proj/results/v5/boston_int.parquet");F=Z[Z.scen=="W:S+A+E+C"].set_index("id");a=F.ahi.values;e=F.two_m.values
def sim(v,n=200):
    o=[]
    for _ in range(n):
        x,y=[np.maximum(np.sqrt(a)+rng.normal(0,np.sqrt(v[0]))+rng.normal(0,np.sqrt(v[1]),len(a)),0)**2 for _ in(0,1)];o.append(((cl(x)==cl(y)).mean(),abs(x-y).mean(),((x>=15)==(y>=15)).mean(),(cl(x)==cl(e)).mean(),abs(x-e).mean()))
    return np.mean(o,0)
v=comp(q);print("components: scorer SD %.3f rest SD %.3f"%tuple(np.sqrt(v)));s=sim(v);print("two scorers, 974 patients: same class %.3f, mean abs diff %.2f, same side of 15 %.3f; network against a new scorer: same class %.3f, MAE %.2f"%tuple(s))
b=[sim(comp(q[:,rng.integers(0,5,5)][:,:,rng.integers(0,12,12)]),20)[0] for _ in range(300)];print("95% interval of same class",np.percentile(b,[2.5,97.5]).round(3))
# how much noise makes two simulated scorers agree in 76% of patients, as observed in 50 patients x 10 scorers (Pitkanen 2025)?
k=min(np.arange(.5,1.6,.05),key=lambda t:abs(sim(v*t*t,30)[0]-.76));print("noise factor matching 0.76:",round(k,2))
from sir_rules import rules
z=Z[Z.scen=="R"];R=rules(z,15);ids=z.id.values;u,iv=np.unique(ids,return_inverse=True);A=z.groupby("id").ahi.first().reindex(u).values
O={}
for _ in range(200):
    x=np.maximum(np.sqrt(A)+rng.normal(0,np.sqrt(v[0]*k*k))+rng.normal(0,np.sqrt(v[1])*k,len(A)),0)**2;p=(x>=15)[iv]
    for n in("always report","four-hour rule","two-part, asymmetric","two-part, conservative","stricter, asymmetric"):c_=R[n];O.setdefault(n,[]).append(((c_[p]==0).mean(),(c_[~p]==1).mean()))
print("rules against a second scorer (missed, overcalled) %, random failures")
for n,w in O.items():print("  ",n,np.round(100*np.mean(w,0),1),"missed 2.5-97.5",np.percentile(100*np.array(w)[:,0],[2.5,97.5]).round(1))
