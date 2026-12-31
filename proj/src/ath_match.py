"""Athens: ten-network average with pooled calibration, against two networks of one fold with the calibration of those same two networks."""
import sys;sys.path.insert(0,"proj/src");from robust import *
I=set(open("proj/results/v5/athens_main_ids.txt").read().split());KS=[FULL,"W:A+E+C","R"]
T=rd("athens");T=T[T.id.isin(I)&T.scen.isin(KS)].reset_index(drop=True)
Z=af2=pd.concat([pd.read_parquet(f"proj/results/athfold_{w}.parquet") for w in(0,1)],ignore_index=True)
def go(s,C,U):
    o={"two-part, 0":[per(U,*s.two(U)).astype(float)],"stricter, 0":[per(U,*rint(s,C,U,.1)).astype(float)]};ids=np.array(sorted(U.id.unique()));qr=qrob2(s,C)
    for j in range(20):
        p=np.random.default_rng([10,j]).permutation(ids);b=lo.fit_base_local(s.F,U[U.id.isin(p[:10])&(U.scen==FULL)]);t=U[~U.id.isin(p[:10])];o.setdefault("stricter, 10",[]).append(per(t,*lo.interval(b,s.ps2,qr,t)).astype(float))
    return {k:pd.concat(v).groupby(level=[0,1]).mean() for k,v in o.items()}
def qrob2(s,C):
    t=s.ps;s.ps=s.ps2;q=qrob(s,C,.1,CAL);s.ps=t
    return q
A=go(*setup(99),T);B=[]
for k in range(5):
    U=af(Z[Z.fold==k].reset_index(drop=True));B.append(go(*setup(k),U))
print("patients",T.id.nunique(),Z.id.nunique())
for m in A:
    b=pd.concat([x[m] for x in B]).groupby(level=[0,1]).mean()
    for z in KS:
        f=lambda q:"cov %.1f [%.1f, %.1f] width %.1f neg-report %.1f repeat %.1f"%(*[100*x for x in summ(q,z)["cov"]],summ(q,z)["width"][0],100*summ(q,z)["miss"][0],100*summ(q,z)["rep"][0]);d=[100*x for x in diff(b,A[m],z,"cov")]
        print(f"{m:14s}{z:12s} TEN {f(A[m])} | PAIR {f(b)} | pair-ten cov %.1f [%.1f, %.1f]"%tuple(d),"folds",[round(100*x[m].loc[z]["cov"].mean()) for x in B])
for z in KS:
    a=T[T.scen==z].assign(z=lambda d:abs(d.A0-d.ahi)).groupby("id").z.mean().mean();U=Z[Z.scen==z].assign(A0=lambda d:d.e/d.s);b=U.assign(z=abs(U.A0-U.ahi)).groupby("fold").z.mean();g=U.groupby(["id","rep"]).A0.std().mean();print(z,"MAE ten %.2f pairs %.2f"%(a,b.mean()),b.round(2).tolist(),"SD between pairs %.2f"%g)
