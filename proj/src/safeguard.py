"""Widen-only safeguard: keep the wider of the intervals from the first hospital's and the local loss part. Equipment tests are run on both groups of 200 patients."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *
SC_=(FULL,"W:A+E+C","R")
def safe(a,b): return np.minimum(a[0],b[0]),np.maximum(a[1],b[1]),a[2]
def say(n,Z):
    for z in SC_: print(n,z,{k:tuple(round(float(x),1) for x in(100*v.loc[z]["cov"].astype(float).mean(),v.loc[z].width.mean(),100*v.loc[z].rep.astype(float).mean())) for k,v in Z.items()},"safeguard-scored",np.round(100*np.array(diff(Z["safe"],Z["scored"],z,"cov")),1),flush=True)
D=rd("mgh");O={};SS={k:Src(KD(k)) for k in range(5)}
for nm in("all","flow","belts","oximeter"):
    X=pd.read_parquet(f"proj/results/cvd_{nm}.parquet");X["A0"]=X.e/X.s;Z={k:[[] for _ in range(20)] for k in("before","scored","both","safe")}
    for k in range(5):
        s=SS[k];Q=lo.quant(s.base,s.ps,s.C,.1);x=X[X.fold==k];A,E=af(x[x.role=="cal"]),af(x[x.role=="test"]);ids=np.array(sorted(A.id.unique()));assert not set(ids)&set(E.id)
        for j in range(20):
            pid=np.random.default_rng([10,j]).permutation(ids);un=A[A.id.isin(pid[:50])];b=lo.fit_base_local(s.F,A[A.id.isin(pid[:10])&(A.scen==FULL)]);p=lo.fit_loss(un,mixw(un),prior=s.ps);a=lo.interval(b,s.ps,Q,E);bb=lo.interval(b,p,Q,E)
            for n,v in dict(before=lo.interval(s.base,s.ps,Q,E),scored=a,both=bb,safe=safe(a,bb)).items():Z[n][j].append(per(E,*v).astype(float))
    for n,v in Z.items():O[nm,n]=sum(pd.concat(q).sort_index() for q in v)/20
    say((nm,O[nm,"safe"].loc["R"].shape[0]),{n:O[nm,n] for n in Z})
s=Src(D);U=rd("ucd");uid=np.array(sorted(U.id.unique()));PC={i:lo.fit_loss(U[U.id!=i],mixw(U[U.id!=i]),prior=s.ps) for i in uid}
for al in(.1,.02):
    Q=lo.quant(s.base,s.ps,s.C,al);Z={k:[] for k in("scored","both","safe")}
    for j in range(20):
        r={k:[] for k in Z}
        for i in uid:
            oth=np.random.default_rng([10,j,int(i[-3:])]).permutation([x for x in uid if x!=i]);b=lo.fit_base_local(s.F,U[U.id.isin(oth[:10])&(U.scen==FULL)]);t=U[U.id==i];a=lo.interval(b,s.ps,Q,t);bb=lo.interval(b,PC[i],Q,t)
            for k,v in dict(scored=a,both=bb,safe=safe(a,bb)).items():r[k].append(per(t,*v).astype(float))
        for k in Z:Z[k].append(pd.concat(r[k]).sort_index())
    for k in Z:O["ucd",al,k]=sum(Z[k])/20
    say(("ucd",al),{k:O["ucd",al,k] for k in Z});o=summ(O["ucd",al,"safe"],"R",2);print("  safeguard R missed %.1f repeat %.1f"%(100*o["miss"][0],100*o["rep"][0]))
Q=lo.quant(s.base,s.ps,s.C,.1);A=rd("apecg");F=A[A.full];E=A[(A.scen=="W:C")&~A.full];r={k:[] for k in("scored","both","safe")}
for _,g in E.iterrows():
    c=F[F["sub"]!=g["sub"]];t=E[E.id==g.id];b=lo.fit_base_local(s.F,c[c.scen==FULL]);a=lo.interval(b,s.ps,Q,t);bb=lo.interval(b,lo.fit_loss(c,mixw(c),prior=s.ps),Q,t)
    for k,v in dict(scored=a,both=bb,safe=safe(a,bb)).items():r[k].append(per(t,*v))
for k in r:O["ap",k]=pd.concat(r[k]).sort_index();print("apnea-ecg",k,{c:round(float(O["ap",k][c].astype(float).mean()),3) for c in("cov","width","rep")})
pickle.dump(O,open("proj/results/safe.pkl","wb"))
