"""Second version at the other sites. The source part is learned from all 974 cross-validated patients."""
import sys;sys.path.insert(0,"proj/src");from eval3 import *
D=rd("mgh");s=Src(D);SRC=s.F;O={}
def lb(loc): return lo.fit_base_local(SRC,loc)
def lp(un): return lo.fit_loss(un,mixw(un),prior=s.ps)
def say(k,ss=(FULL,"W:A+E+C","R")):
    for z in ss: o=summ(O[k],z,1000);print(k,z," ".join(f"{a} {x[0]:.3f}[{x[1]:.3f},{x[2]:.3f}]" for a,x in o.items()),flush=True)
if __name__=="__main__":
    U=rd("ucd");uid=np.array(sorted(U.id.unique()));z0=np.zeros(len(U));A=U.A0.values
    O["ucd","ign"]=per(U,*s.ign(U));O["ucd","raw"]=per(U,z0,z0,A,(A>=15).astype(int));O["ucd","4h"]=per(U,z0,z0,A,r4(U,A));O["ucd","ign98"]=per(U,*s.ign(U,.02))
    for q_ in(FULL,"W:A+E+C"): z=U[U.scen==q_];print("ucd raw",q_,{k:round(float(v),3) for k,v in met(z.ahi.values,z.A0.values).items()})
    PC={i:lp(U[U.id!=i]) for i in uid};Qs={a:lo.quant(s.base,s.ps,s.C,a) for a in(.02,.05,.1,.2,.3)}
    for k in(0,5,10,24):
        for a in Qs:
            Z=[];Y=[]
            for j in range(20 if 0<k<24 else 1):
                r=[];y=[]
                for i in uid:
                    oth=np.random.default_rng([k,j,int(i[-3:])]).permutation([x for x in uid if x!=i]);b=lb(U[U.id.isin(oth[:k])&(U.scen==FULL)]);t=U[U.id==i];r.append(per(t,*lo.interval(b,PC[i],Qs[a],t)).astype(float));y.append(per(t,*lo.interval(b,s.ps,Qs[a],t)).astype(float))
                Z.append(pd.concat(r).sort_index());Y.append(pd.concat(y).sort_index())
            O["ucd","both",k,a]=sum(Z)/len(Z);O["ucd","scored",k,a]=sum(Y)/len(Y)
    for k in("ign","raw","4h"): say(("ucd",k))
    for k in(0,10): say(("ucd","scored",k,.1));say(("ucd","both",k,.1))
    say(("ucd","both",10,.05));say(("ucd","both",10,.02));say(("ucd","both",24,.02))
    # Apnea-ECG
    A=rd("apecg");F=A[A.full];E=A[(A.scen=="W:C")&~A.full];SB=E.set_index("id")["sub"]
    def loc(par):
        r=[]
        for _,g in E.iterrows():
            c=F[F["sub"]!=g["sub"]];r.append([x[0] for x in lo.interval(lb(c[c.scen==FULL]) if par else s.base,lp(c),Qs[.1],E[E.id==g.id])])
        return np.array(r).T
    O["ap","ign"]=per(E,*s.ign(E));O["ap","source"]=per(E,*s.two(E));O["ap","unscored"]=per(E,*loc(0));O["ap","both"]=per(E,*loc(1))
    for k in("ign","source","unscored","both"): say(("ap",k),("W:C",))
    z=A[A.scen=="W:C"];print("apecg raw 70",{k:round(float(v),3) for k,v in met(z.ahi.values,z.A0.values).items()})
    I=rd("ipa");O["ipa","source"]=per(I,*s.two(I));say(("ipa","source"),(FULL,"W:A+E+C"));l,h,p=s.two(I[I.scen==FULL]);print("ipa",l.round(1),h.round(1),p.round(1),I[I.scen==FULL].ahi.round(1).tolist())
    pickle.dump(O,open(f"proj/results/eval3_sites_{SD}.pkl","wb"))
