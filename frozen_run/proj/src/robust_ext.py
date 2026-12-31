"""Robust calibration outside the first hospital: Dublin (ten scored nights + safeguard), faulty sensors, and against simply lowering the level."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from robust import *
def safe(a,b): i=(b[1]-b[0])>(a[1]-a[0]);return tuple(np.where(i,y,x) for x,y in zip(a,b))
def show(n,q,zs):
    for z in zs: o=summ(q,z,1000);print(n,z," ".join(f"{c} {o[c][0]*(1 if c=='width' else 100):.1f}[{o[c][1]*(1 if c=='width' else 100):.1f},{o[c][2]*(1 if c=='width' else 100):.1f}]" for c in("cov","width","miss","rep")),flush=True)
O={}
print("== lower level instead of robust calibration (same patients, two-part)")
for k in range(5):
    s,C=setup(k);E=pd.concat([D[D.fold==k],N[N.fold==k]],ignore_index=True);E=E[E.scen.isin(["R","M","MNAR-ev","S3-most","W:A+E+C",FULL])]
    for a in(.03,.05): O.setdefault(a,[]).append(per(E,*s.two(E,a)))
for a in O: show(f"two-part {1-a:.2f}",pd.concat(O[a]).sort_index(),["R","M","MNAR-ev","S3-most","W:A+E+C",FULL])
print("== Dublin");s=Src(D);C=pd.concat([D,N],ignore_index=True);X=C[C.scen.isin(["MCAR","INT","MAR","MNAR-ev"])];K=D[D.scen!="M"];p2=lo.fit_loss(pd.concat([K,X]),np.r_[mixw(K),np.full(len(X),mixw(K).mean()*1.5)]);s.ps=p2
U=rd("ucd");uid=np.array(sorted(U.id.unique()));PC={i:lo.fit_loss(U[U.id!=i],mixw(U[U.id!=i]),prior=p2) for i in uid};Z={}
for a in(.1,.02):
    q=qrob(s,C,a,CAL)
    for j in range(20):
        r={}
        for i in uid:
            oth=np.random.default_rng([10,j,int(i[-3:])]).permutation([x for x in uid if x!=i]);b=lo.fit_base_local(s.F,U[U.id.isin(oth[:10])&(U.scen==FULL)]);t=U[U.id==i];x=lo.interval(b,p2,q,t);y=lo.interval(b,PC[i],q,t)
            for n,v in(("scored only",x),("safeguard",safe(x,y)),("no local nights",lo.interval(s.base,p2,q,t))):r.setdefault(n,[]).append(per(t,*v).astype(float))
        for n in r:Z.setdefault((n,a),[]).append(pd.concat(r[n]).sort_index())
Z={k:sum(v)/20 for k,v in Z.items()};pickle.dump(Z,open("proj/results/v4/robust_ucd.pkl","wb"))
for (n,a),q in Z.items(): show(f"Dublin robust {1-a:.2f} {n}",q,[FULL,"W:A+E+C","R"])
print("== faulty sensors");F=pd.read_parquet("proj/results/v4/faults.parquet");F["A0"]=F.e/F.s;F["AF"]=np.nan;F=F.rename(columns={"scen":"mode"});R=[]
for k in range(5): s,C=setup(k);E=F[F.fold==k].copy();E["scen"]=E.fault+" | "+E["mode"];R.append(per(E,*rint(s,C,E,.1)))
R=pd.concat(R).sort_index();pickle.dump(R,open("proj/results/v4/robust_faults.pkl","wb"));show("robust",R,[z for z in sorted(set(R.index.get_level_values(0))) if "detector" in z or "as is" in z])
