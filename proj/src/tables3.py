"""Every table and quoted number of the paper, from stored results."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *;import glob
from sklearn.linear_model import Ridge
P_="proj/paper/";H=pickle.load(open("proj/results/eval3_mgh_1-2.pkl","rb"));U=pickle.load(open("proj/results/eval3_sites_1-2.pkl","rb"));P=H["pt"];cl=lambda x:np.digitize(x,[5,15,30]);p1=lambda x:f"{100*x:.1f}"
def bci(v,B=2000): v=np.asarray(v,float);ix=np.random.default_rng(7).integers(0,len(v),(B,len(v)));return v.mean(),*np.percentile(v[ix].mean(1),[2.5,97.5])
# ---- algorithms, same folds
A=[pd.read_parquet("proj/results/alg_night.parquet")]+[pd.read_parquet(f) for f in sorted(glob.glob("proj/results/alg_gru?.parquet")+glob.glob("proj/results/alg_lgb?.parquet"))];A=pd.concat(A,ignore_index=True)
N=P.assign(meth="Convolutional-recurrent network")[["id","ahi","scen","rep","fold","meth"]].assign(A0=P.A0.values);A=pd.concat([A[["id","ahi","scen","rep","fold","meth","A0"]],N],ignore_index=True);A=A[A.scen!="M"]
SHORT={"Support vector regression":"Support vectors","k-nearest neighbours":"Nearest neighbours","Gradient boosting, night":"Boosting, night","Gradient boosting, epoch":"Boosting, epoch","Mix of the three epoch models":"Mix of the last three"}
E3=["Gradient boosting, epoch","Recurrent network","Convolutional-recurrent network"]
if all((A.meth==m).any() for m in E3):
    W=A[A.meth.isin(E3)].assign(A0=lambda d:np.sqrt(d.A0)).pivot_table(index=["id","scen","rep","fold","ahi"],columns="meth",values="A0").dropna().reset_index();A=pd.concat([A,W.assign(meth="Mix of the three epoch models",A0=W[E3].mean(axis=1)**2)[A.columns]],ignore_index=True)
OR=["k-nearest neighbours","Ridge regression","Multilayer perceptron","Support vector regression","Random forest","Extra trees","Gradient boosting, night"]+E3+["Mix of the three epoch models"]
def cell(m,s):
    g=A[(A.meth==m)&(A.scen==s)];e=g.assign(e=abs(g.A0-g.ahi),k=cl(g.A0)==cl(g.ahi)).groupby("id")[["e","k"]].mean();return e
T=[r"\begin{tabular}{@{}lcccccc@{}}",r"\toprule",r" & \multicolumn{2}{c}{No sensor lost} & \multicolumn{2}{c}{SpO$_2$ lost} & \multicolumn{2}{c}{Random times}\\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",r"Algorithm & MAE & Acc. & MAE & Acc. & MAE & Acc.\\ \midrule"];R={}
for m in OR:
    if not (A.meth==m).any():continue
    if m==E3[0]:T.append(r"\midrule")
    c=[]
    for s in(FULL,"W:A+E+C","R"): e=cell(m,s);R[m,s]=e;c+=[f"{e.e.mean():.2f}",p1(e.k.mean())]
    b=m==E3[2];T.append((r"\textbf{Conv.-recurrent (used)}" if b else SHORT.get(m,m))+" & "+" & ".join(r"\textbf{%s}"%x if b else x for x in c)+r" \\")
open(P_+"tab_alg.tex","w").write("\n".join(T+[r"\bottomrule\end{tabular}"]))
print(open(P_+"tab_alg.tex").read())
for m in OR:
    if (m,FULL) in R:
        for s in(FULL,"W:A+E+C","R"): print("diff used -",m,s,"MAE",np.round(bci(R[E3[2],s].e-R[m,s].e),2),"acc",np.round(100*np.array(bci(R[E3[2],s].k.astype(float)-R[m,s].k.astype(float))),1))
for s in(FULL,"W:S+E+C","W:S+A+C","W:S+A+E","W:A+E+C","W:C","R"): e=cell(E3[2],s);z=P[P.scen==s];print("used",s,"MAE",np.round(bci(e.e),2),"acc",np.round(100*np.array(bci(e.k.astype(float))),1),{k:round(float(v),3) for k,v in pd.DataFrame([met(q.ahi.values,q.A0.values) for _,q in z.groupby("rep")]).mean().items() if k in("R2","kappa","within1","sens15","spec15","b0","b3","slope","bias")})
z=P[P.scen=="M"];print("MIMIC dropout MAE",np.round(bci(abs(z.pt-z.ahi).groupby(z.id).mean()),2),"acc",round(np.mean(cl(z.pt)==cl(z.ahi)),3))
# subset vote (frozen)
W=P[P.scen.str.startswith("W")].pivot(index="id",columns="scen",values="A0");f=P.drop_duplicates("id").set_index("id").loc[W.index];h=np.empty(len(W))
from sklearn.linear_model import RidgeCV;from sklearn.pipeline import make_pipeline;from sklearn.preprocessing import StandardScaler
for k in range(5):
    i=f.fold.values==k;c=KD(k);c=c[c.scen.str.startswith("W")];X=c.pivot(index="id",columns="scen",values="A0")[W.columns];y=c.drop_duplicates("id").set_index("id").ahi.loc[X.index];assert not set(X.index)&set(W.index[i]);h[i]=make_pipeline(StandardScaler(),RidgeCV(np.logspace(-1,3,15))).fit(np.sqrt(X),np.sqrt(y)).predict(np.sqrt(W[i]))**2
S=json.load(open("proj/results/split.json"))["split"];ho=f.index.isin([p.split("/")[-1][:-4] for k in("calib","test") for p in S[k]])
print("subset vote: acc all",np.round(100*np.array(bci(cl(h)==cl(f.ahi))),1),"400",p1((cl(h)==cl(f.ahi))[ho].mean()),"MAE",round(abs(h-f.ahi).mean(),2))
# selective accuracy: keep the nights whose interval is least ambiguous
z=P[P.scen==FULL].set_index("id");o=H["two",.1].loc[FULL];d=np.min([abs(np.sqrt(z.A0)-np.sqrt(t)) for t in(5,15,30)],0);ok=cl(z.A0)==cl(z.ahi);r=np.argsort(-d);print("selective 4-class accuracy",{q:p1(ok[r[:int(len(r)*q)]].mean()) for q in(1,.9,.8,.7,.6,.5)})
b=np.min([abs(z.ahi-t) for t in(5,15,30)],0);print("by distance of reference to a threshold",{(lo_,hi):(int(((b>=lo_)&(b<hi)).sum()),p1(ok[(b>=lo_)&(b<hi)].mean())) for lo_,hi in((0,1),(1,2),(2,4),(4,99))})
# ---- intervals and rules
SS=((FULL,"none"),("W:A+E+C","S"),("R","R"),("M","M"));sm=lambda k,s:summ(H[k],s,2)
i_=lambda l,k:l+" & "+" & ".join("%.1f (%.1f)"%(100*sm(k,s)["cov"][0],sm(k,s)["width"][0]) for s,_ in SS)+r" \\"
d_=lambda l,k:l+" & "+" & ".join("%.1f / %.1f"%(100*sm(k,s)["miss"][0],100*sm(k,s)["rep"][0]) for s,_ in SS)+r" \\"
T=[r"\begin{tabular}{@{}lcccc@{}}",r"\toprule",r" & None & SpO$_2$ lost & Random & Real\\",r" & lost & all night & times & dropout\\ \midrule",r"\multicolumn{5}{@{}l}{\textit{Coverage, \% (mean width, events/h)}}\\",i_("90\\%, ignores the loss",("ign",.1)),i_("90\\%, treat as lost all night",("msk",.1)),i_("90\\%, two-part (proposed)",("two",.1)),i_("98\\%, two-part (proposed)",("two",.02)),r"\midrule",r"\multicolumn{5}{@{}l}{\textit{Missed, \% / repeat tests, \%}}\\",d_("Always report",("raw",0)),d_(r"4-hour rule \cite{kapur17}",("4h",0)),d_("Ignores the loss, 90\\%",("ign",.1)),d_("Treat as lost all night, 90\\%",("msk",.1)),d_("Two-part, 90\\% (proposed)",("two",.1)),d_("Two-part, 98\\% (cautious)",("two",.02)),r"\bottomrule\end{tabular}"]
open(P_+"tab_dec.tex","w").write("\n".join(T));print("\n".join(T))
for k in(("two",.1),("two",.02),("ign",.1),("4h",0),("raw",0)):
    for s in("R","M","W:A+E+C","W:S+E+C"): o=summ(H[k],s);print(k,s,{c:np.round(100*np.array(o[c]),1).tolist() for c in("cov","miss","rep","fp")},"w",round(o["width"][0],1))
for a,b in((("two",.1),("4h",0)),(("two",.02),("4h",0)),(("two",.1),("ign",.1))):
    for s in("R","M","W:A+E+C"): print(a,"-",b,s,"missed",np.round(100*np.array(diff(H[a],H[b],s,"miss",1)),1),"repeat",np.round(100*np.array(diff(H[a],H[b],s,"rep")),1),"cov",np.round(100*np.array(diff(H[a],H[b],s,"cov")),1))
w=H["two",.1].loc["R"];print("cov by class R",[p1(w["cov"][cl(w.ahi)==j].mean()) for j in range(4)])
z=P[P.scen=="R"].assign(b=lambda d:np.digitize(d.l0,[1e-9,.5]))
subs=sorted(x for x in P.scen.unique() if x.startswith("W"));c={k:[sm((k,.1),s)["cov"][0] for s in subs] for k in("two","ign")};print("15 subsets cov two",p1(min(c["two"])),p1(max(c["two"])),"ign with S",p1(min(v for v,s in zip(c["ign"],subs) if "S" in s)),p1(max(c["ign"])),"no S",p1(min(c["ign"])),p1(max(v for v,s in zip(c["ign"],subs) if "S" not in s)))
# shrinkage
SH=[]
for m in OR:
    for s in subs:
        g=A[(A.meth==m)&(A.scen==s)]
        if len(g): h_=(P[P.scen==s].A0.values,P[P.scen==s].ahi.values) if m==E3[2] else (g.A0.values,g.ahi.values);cr=np.corrcoef(h_[0],h_[1])[0,1]**2;SH.append(dict(meth=m,scen=s,R2=cr,slope=np.polyfit(h_[1],h_[0],1)[0]))
SH=pd.DataFrame(SH);SH.to_parquet("proj/results/shrink3.parquet")
for m,g in SH.groupby("meth"): print("shrink",m,len(g),"r",round(np.corrcoef(g.R2,g.slope)[0,1],3),"gap",round((g.slope-g.R2).mean(),3))
B={}
for s in subs:
    z=P[P.scen==s]
    for j in range(4): B[s,j]=bci((z.A0-z.ahi)[cl(z.ahi)==j])
    if s in(FULL,"W:A+E+C","W:C"): print("raw bias",s,[np.round(B[s,j],1).tolist() for j in range(4)],"mean",round((z.A0-z.ahi).mean(),1))
pickle.dump(dict(B=B,cov={(k,s):summ(H[k,.1],s)["cov"] for k in("two","ign") for s in subs}),open("proj/results/fig3data.pkl","wb"))
# Dublin
for a,b,s,c,w in((("ucd","both",10,.1),("ucd","scored",10,.1),"W:A+E+C","cov",None),(("ucd","both",10,.1),("ucd","scored",10,.1),"R","ae",None),(("ucd","both",10,.1),("ucd","scored",0,.1),"R","cov",None),(("ucd","both",10,.02),("ucd","4h"),"R","miss",1),(("ucd","both",10,.02),("ucd","4h"),"R","rep",None),(("ucd","both",10,.1),("ucd","4h"),"R","rep",None)): print("Dublin",a,"-",b,s,c,np.round((100 if c!="ae" else 1)*np.array(diff(U[a],U[b],s,c,w)),1))
