"""Checks a reviewer would ask for, all from stored out-of-fold estimates of the 974 patients."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *
O=pickle.load(open("proj/results/eval3_mgh_1-2.pkl","rb"));P=O["pt"];D=rd("mgh");cl=lambda x:np.digitize(x,[5,15,30]);S=json.load(open("proj/results/split.json"))["split"]
ho={p.split("/")[-1][:-4] for k in("calib","test") for p in S[k]};R_={}
def f(o,cs=("ae","cov","width","miss","rep")): return " ".join(f"{c} {o[c][0]*(1 if c in('ae','width') else 100):.1f}[{o[c][1]*(1 if c in('ae','width') else 100):.1f},{o[c][2]*(1 if c in('ae','width') else 100):.1f}]" for c in cs)
sub=lambda q,ids:q[q.index.get_level_values("id").isin(ids)]
print("== held-out 400 only")
for k in(("two",.1),("two",.02),("ign",.1),("4h",0)):
    for s in(FULL,"W:A+E+C","R","M"): print(k,s,f(summ(sub(O[k],ho),s)))
for a,b in((("two",.1),("4h",0)),(("two",.1),("ign",.1))):
    for s in("R","M"): print("400 diff",a,b,s,"miss",np.round(100*np.array(diff(sub(O[a],ho),sub(O[b],ho),s,"miss",1)),1),"rep",np.round(100*np.array(diff(sub(O[a],ho),sub(O[b],ho),s,"rep")),1))
print("== effort only, same hospital as Nassi 2022")
for s in("W:E","W:S","W:S+A","W:S+E","W:S+A+E"):
    z=P[P.scen==s];print(s,"MAE",round(abs(z.pt-z.ahi).mean(),2),"acc",round(100*(cl(z.pt)==cl(z.ahi)).mean(),1),"R2",round(np.corrcoef(z.A0,z.ahi)[0,1]**2,3))
print("== age and sex")
G=pd.read_csv("proj/data/age-sex.csv").set_index("Record");ids=P.drop_duplicates("id").set_index("id");ids["sex"]=G.Sex.reindex(ids.index);ids["age"]=pd.to_numeric(G.Age.reindex(ids.index),errors="coerce");print(ids.sex.value_counts().to_dict(),ids.age.describe().round(1).to_dict())
for n,g in(("men",ids.index[ids.sex=="M"]),("women",ids.index[ids.sex=="F"]),("<50",ids.index[ids.age<50]),("50-64",ids.index[(ids.age>=50)&(ids.age<65)]),(">=65",ids.index[ids.age>=65])):
    z=P[P.scen.eq(FULL)&P.id.isin(g)];q=sub(O["two",.1],g);print(n,len(z),"acc",round(100*(cl(z.pt)==cl(z.ahi)).mean(),1),"mean AHI",round(z.ahi.mean(),1),"| none",f(summ(q,FULL)),"| R",f(summ(q,"R")),"| 4h R",f(summ(sub(O["4h",0],g),"R"),("miss","rep")))
print("== same number of repeats")
L=np.array([.02,.03,.04,.05,.07,.1,.13,.17,.2,.25,.3,.4]);T={}
for k in sorted(D.fold.unique()):
    s=Src(D[D.fold!=k]);E=D[(D.fold==k)];E=E[E.scen.isin([FULL,"W:A+E+C","R","M"])]
    for a in L: T.setdefault(("two",a),[]).append(per(E,*s.two(E,a)));T.setdefault(("ign",a),[]).append(per(E,*s.ign(E,a)))
    for h in(2,3,4,5,6): 
        for n,g in(("SA",(0,1)),("S",(0,))):
            v=np.min([(1-E[f"l{i}"])*E.trt for i in g],0);c=np.where(v>=h,(E.A0>=15).astype(int),2);z=np.zeros(len(E));T.setdefault((f"hours-{n}",h),[]).append(per(E,z,z,E.A0.values,c))
T={k:pd.concat(v).sort_index() for k,v in T.items()};pickle.dump(T,open("proj/results/review_curves.pkl","wb"))
for s in("R","M"):
    for k in T: o=summ(T[k],s,0) if 0 else summ(T[k],s,2);print(s,k,"miss %.2f rep %.1f fp %.1f"%(100*o["miss"][0],100*o["rep"][0],100*o["fp"][0]))
print("== other cut-offs")
for t in(5,30):
    X=[]
    for k in sorted(D.fold.unique()):
        s=Src(D[D.fold!=k]);E=D[(D.fold==k)&D.scen.isin(["R","M"])];l,h,m=s.two(E,.1);c=np.where(m>=t,1,np.where(h<t,0,2));v=np.minimum(1-E.l0,1-E.l1)*E.trt;c4=np.where(v>=4,(E.A0>=t).astype(int),2);X.append(pd.DataFrame(dict(id=E.id,scen=E.scen,ahi=E.ahi,c=c,c4=c4)))
    X=pd.concat(X)
    for s in("R","M"):
        z=X[X.scen==s]
        for c in("c","c4"): p=z[z.ahi>=t];print("cut",t,s,"two-part" if c=="c" else "4h","miss %.1f rep %.1f"%(100*(p[c]==0).mean(),100*(z[c]==2).mean()))
