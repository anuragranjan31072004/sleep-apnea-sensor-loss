"""Equipment changes, second version. Source part from the 574 development patients; one evaluation half supplies the clinic's earlier nights, the other its new patients."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *;import os
D=rd("mgh");S=json.load(open("proj/results/split.json"))["split"];dv={p.split("/")[-1][:-4] for k in("train","tune") for p in S[k]};s=Src(D[D.id.isin(dv)]);Qs=lo.quant(s.base,s.ps,s.C,.1);O={}
for nm in("all","flow","belts","oximeter"):
    f=f"proj/results/cvd_{nm}.parquet"
    if not os.path.exists(f):continue
    X=af(pd.read_parquet(f));A,E=X[X.split=="calib"],X[X.split=="test"];ids=np.array(sorted(A.id.unique()));O[nm,"before"]=per(E,*lo.interval(s.base,s.ps,Qs,E));Z={k:[] for k in("scored","unscored","both")}
    for j in range(10):
        pid=np.random.default_rng([10,j]).permutation(ids);un=A[A.id.isin(pid[:50])];b=lo.fit_base_local(s.F,A[A.id.isin(pid[:10])&(A.scen==FULL)]);p=lo.fit_loss(un,mixw(un),prior=s.ps)
        for k,(bb,pp) in dict(scored=(b,s.ps),unscored=(s.base,p),both=(b,p)).items():Z[k].append(per(E,*lo.interval(bb,pp,Qs,E)).astype(float))
    for k,v in Z.items():O[nm,k]=sum(v)/10
    for k in("before","scored","unscored","both"):
        for z in(FULL,"W:A+E+C","R"): o=summ(O[nm,k],z,500);print(nm,k,z," ".join(f"{a} {o[a][0]:.3f}[{o[a][1]:.2f},{o[a][2]:.2f}]" for a in("ae","bias","cov","width","miss","rep")))
pickle.dump(O,open("proj/results/dev3.pkl","wb"))
