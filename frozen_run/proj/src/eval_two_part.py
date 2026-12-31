"""Two-part local calibration: k scored complete nights for the base part, unscored complete nights for the loss part."""
import sys;sys.path.insert(0,"proj/src");from eval_local import *
SRC=pd.concat([T,C])[lambda d:d.scen==FULL]
def scoredonly(E,c,k_):   # comparison: same k scored nights, loss part copied from the source hospital
    return lo.interval(lo.fit_base_local(SRC,k_),ps,Q,E)
out={}
D=af(pd.read_parquet("proj/results/nights_device.parquet"));A,E=D[D.split=="calib"],D[D.split=="test"];ids=np.array(sorted(A.id.unique()))
P200=lo.fit_loss(A[A.id.isin(np.random.default_rng(1).choice(ids,50,False))],mixw(A[A.id.isin(np.random.default_rng(1).choice(ids,50,False))]),prior=ps)
for k in(0,5,10,20,40):
    Z1=[];Z2=[]
    for j in range(20):
        r=np.random.default_rng([k,j]);pid=r.permutation(ids);un=A[A.id.isin(pid[:50])];sc=A[A.id.isin(pid[:k])&(A.scen==FULL)]
        b=lo.fit_base_local(SRC,sc);p=lo.fit_loss(un,mixw(un),prior=ps);Z1.append(per(E,lo.interval(b,p,Q,E)).astype(float));Z2.append(per(E,lo.interval(b,ps,Q,E)).astype(float))
    out["dev",k,"both"]=sum(Z1)/20;out["dev",k,"scored only"]=sum(Z2)/20
U=get("ucd");uid=np.array(sorted(U.id.unique()))
for k in(0,5,10,24):
    Z1=[];Z2=[]
    for j in range(20 if 0<k<24 else 1):
        a=[];b_=[]
        for i in uid:
            oth=np.array([x for x in uid if x!=i]);r=np.random.default_rng([k,j,int(i[-3:])]);un=U[U.id!=i];sc=U[U.id.isin(r.permutation(oth)[:k])&(U.scen==FULL)];t=U[U.id==i];b=lo.fit_base_local(SRC,sc)
            if j==0: PC=globals().setdefault("PC",{}); PC.setdefault(i,lo.fit_loss(un,mixw(un),prior=ps))
            a.append(per(t,lo.interval(b,PC[i],Q,t)).astype(float));b_.append(per(t,lo.interval(b,ps,Q,t)).astype(float))
        Z1.append(pd.concat(a).sort_index());Z2.append(pd.concat(b_).sort_index())
    out["ucd",k,"both"]=sum(Z1)/len(Z1);out["ucd",k,"scored only"]=sum(Z2)/len(Z2)
pickle.dump(out,open("proj/results/two_part.pkl","wb"))
for k,q in out.items():
    for s in(FULL,"W:A+E+C","R"): o=summ(q,s,300);print(k,s," ".join(f"{a} {x[0]:.3f}[{x[1]:.2f},{x[2]:.2f}]" for a,x in o.items()))
