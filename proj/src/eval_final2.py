"""Final evaluation of the two-part calibration (frozen). Writes results/final2.pkl"""
import sys;sys.path.insert(0,"proj/src");from eval_local import *
SRC=pd.concat([T,C])[lambda d:d.scen==FULL]; O={}
def say(k,q,ss=(FULL,"W:A+E+C","R")):
    for s in ss: o=summ(q,s,1000);print(k,s," ".join(f"{a} {x[0]:.3f}[{x[1]:.3f},{x[2]:.3f}]" for a,x in o.items()),flush=True)
# 1 confirmation: three single equipment changes
for nm in("flow","belts","oximeter"):
    D=af(pd.read_parquet(f"proj/results/nights_device_{nm}.parquet"));A,E=D[D.split=="calib"],D[D.split=="test"];ids=np.array(sorted(A.id.unique()))
    O[nm,"source"]=per(E,lo.interval(base,ps,Q,E));Z={k:[] for k in("scored only","unscored only","both")}
    for j in range(20):
        pid=np.random.default_rng([10,j]).permutation(ids);un=A[A.id.isin(pid[:50])];sc=A[A.id.isin(pid[:10])&(A.scen==FULL)];b=lo.fit_base_local(SRC,sc);p=lo.fit_loss(un,mixw(un),prior=ps)
        for k,(bb,pp) in {"scored only":(b,ps),"unscored only":(base,p),"both":(b,p)}.items(): Z[k].append(per(E,lo.interval(bb,pp,Q,E)).astype(float))
    for k,v in Z.items(): O[nm,k]=sum(v)/20
    for k in("source","scored only","unscored only","both"): say((nm,k),O[nm,k])
# 2 how many unscored nights at Dublin (10 scored)
U=get("ucd");uid=np.array(sorted(U.id.unique()))
for n in(5,10,15,24):
    Z=[]
    for j in range(10 if n<24 else 1):
        a=[]
        for i in uid:
            oth=np.random.default_rng([n,j,int(i[-3:])]).permutation([x for x in uid if x!=i]);un=U[U.id.isin(oth[:n])];sc=U[U.id.isin(oth[:min(10,n)])&(U.scen==FULL)];t=U[U.id==i]
            a.append(per(t,lo.interval(lo.fit_base_local(SRC,sc),lo.fit_loss(un,mixw(un),prior=ps),Q,t)).astype(float))
        Z.append(pd.concat(a).sort_index())
    O["ucd_n",n]=sum(Z)/len(Z);say(("ucd_n",n),O["ucd_n",n])
# 3 main hospital, calibration and test halves swapped
N=af(loadn("test")[lambda d:d.meth==M]);C2=C
O["mgh","two"]=per(N,lo.interval(base,ps,Q,N));bs=lo.fit_base(pd.concat([T,N])[lambda d:d.scen==FULL]);Qw=lo.quant(bs,ps,N[N.scen=="R"]);O["mgh_swap","two"]=pd.concat([O["mgh","two"],per(C,lo.interval(bs,ps,Qw,C))]).sort_index()
ag=lambda K:conformal(R.ag,K[K.scen==FULL]);O["mgh","ignore"]=per(N,interval(R.ag,ag(C),N));O["mgh_swap","ignore"]=pd.concat([O["mgh","ignore"],per(C,interval(R.ag,ag(N),C))]).sort_index()
def rule4(E):
    ok=np.minimum(1-E.l0,1-E.l1).values*E.trt.values>=4;c=np.where(ok,(E.A0>=15).astype(int),2);return pd.DataFrame(dict(id=E.id.values,scen=E.scen.values,ahi=E.ahi.values,ae=0.,bias=0.,cov=0.,width=0.,miss=c==0,rep=c==2)).groupby(["scen","id"]).mean()
O["mgh","4h"]=rule4(N);O["mgh_swap","4h"]=pd.concat([rule4(N),rule4(C)]).sort_index()
for k in(("mgh","two"),("mgh","ignore"),("mgh","4h"),("mgh_swap","two"),("mgh_swap","ignore"),("mgh_swap","4h")): say(k,O[k],(FULL,"W:S+E+C","W:A+E+C","P:S:0.5","R"))
def diff(a,b,s,col,sick):
    x,y=a.loc[s],b.loc[s];g=(x[col]-y[col]).values.astype(float);p=x.ahi.values>=15 if sick else np.ones(len(x),bool);n=len(g);ix=np.random.default_rng(7).integers(0,n,(2000,n));d=(g[ix]*p[ix]).sum(1)/p[ix].sum(1);return round(100*g[p].mean(),1),np.percentile(100*d,[2.5,97.5]).round(1)
for h in("mgh","mgh_swap"):
    for b in("4h","ignore"):
        for s in("R","W:A+E+C"): print(h,"two -",b,s,"missed",*diff(O[h,"two"],O[h,b],s,"miss",True),"repeat",*diff(O[h,"two"],O[h,b],s,"rep",False),"cov",*diff(O[h,"two"],O[h,b],s,"cov",False))
tp=pickle.load(open("proj/results/two_part.pkl","rb"))
for s in("W:A+E+C","R"): print("ucd both-scored k10",s,"cov",*diff(tp["ucd",10,"both"],tp["ucd",10,"scored only"],s,"cov",False),"ae",*diff(tp["ucd",10,"both"],tp["ucd",10,"scored only"],s,"ae",False));print("dev both k10 - k0 src",s,"cov",*diff(tp["dev",10,"both"],tp["dev",0,"scored only"],s,"cov",False))
# 4 by share of the night without oximetry, random failures, 400 patients
def strat(E,I,I2):
    l,h,m=I;l2,h2,m2=I2;a=E.ahi.values;return pd.DataFrame(dict(id=E.id.values,b=np.digitize(E.l0.values,[1e-9,.5]),p=a>=15,c=(l<=a)&(a<=h),ci=(l2<=a)&(a<=h2),ms=(m<15)&(h<15),mi=(m2<15)&(h2<15)))
W=pd.concat([strat(N[N.scen=="R"],lo.interval(base,ps,Q,N[N.scen=="R"]),interval(R.ag,ag(C),N[N.scen=="R"])),strat(C[C.scen=="R"],lo.interval(bs,ps,Qw,C[C.scen=="R"]),interval(R.ag,ag(N),C[C.scen=="R"]))]);W["cases"]=1
O["strat"]=W;print(W.groupby("b").agg(n=("cases","size"),c=("c","mean"),ci=("ci","mean")),W[W.p].groupby("b")[["ms","mi"]].mean())
# 5 complete-night accuracy on 400 patients no network was trained on
Z=pd.concat([loadn("test"),loadn("calib")]);Z=Z[Z.scen==FULL].assign(ae=lambda d:abs(d.A0-d.ahi)).pivot(index="id",columns="meth",values="ae")
for m in("gru_full_1","full","gru_drop_1"): g=(Z.gru_drop_ens-Z[m]).values;ix=np.random.default_rng(7).integers(0,400,(2000,400));print("complete nights, used -",m,g.mean().round(2),np.percentile(g[ix].mean(1),[2.5,97.5]).round(2),"MAEs",Z.gru_drop_ens.mean().round(2),Z[m].mean().round(2))
# 6 Apnea-ECG, both parts from its 8 complete nights
A=pd.read_parquet("proj/results/nights_gru_apecg.parquet");A=af(A);F=A[A.full];E=A[A.scen=="W:C"];r=[]
for i,(k,g) in enumerate(E.iterrows()):
    c=F[F["sub"]!=g["sub"]];r.append([x[0] for x in lo.interval(lo.fit_base_local(SRC,c[c.scen==FULL]),lo.fit_loss(c,mixw(c),prior=ps),Q,E.iloc[[i]])])
r=np.array(r);q=~E.full.values;a=E.ahi.values;print("apecg both n",q.sum(),"cov",((r[:,0]<=a)&(a<=r[:,1]))[q].mean().round(3),"width",(r[:,1]-r[:,0])[q].mean().round(1),"MAE",abs(r[:,2]-a)[q].mean().round(2),"missed",((r[:,2]<15)&(r[:,1]<15))[q&(a>=15)].mean(),"repeat",((r[:,2]<15)&(r[:,1]>=15))[q].mean().round(3),"subjects",E["sub"][q].nunique())
O["apecg"]=dict(r=r,a=a,q=q);pickle.dump(O,open("proj/results/final2.pkl","wb"))
