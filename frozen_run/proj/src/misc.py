"""Sensor interactions, selective accuracy, paired tests with Holm correction, size of the network."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *;import itertools
P=pickle.load(open("proj/results/eval3_mgh_1-2.pkl","rb"))["pt"];cl=lambda x:np.digitize(x,[5,15,30]);W=P[P.scen.str.startswith("W:")].pivot(index="id",columns="scen",values="A0");a=P.drop_duplicates("id").set_index("id").ahi.reindex(W.index).values
def v(S,i=slice(None)): return 0. if not S else np.corrcoef(W["W:"+"+".join(g for g in "SAEC" if g in S)].values[i],a[i])[0,1]**2
r=np.random.default_rng(7);from math import factorial as F
def inter(p,q,i):
    o=[g for g in "SAEC" if g not in(p,q)];t=0
    for k in range(3):
        for T in itertools.combinations(o,k): T=set(T);t+=F(k)*F(2-k)/F(3)*(v(T|{p,q},i)-v(T|{p},i)-v(T|{q},i)+v(T,i))
    return t
print("Shapley interaction (share of variance; negative = the two carry the same information)")
for p,q in itertools.combinations("SAEC",2): b=[inter(p,q,r.integers(0,len(a),len(a))) for _ in range(500)];print(p,q,"%.3f [%.3f, %.3f]"%(inter(p,q,slice(None)),*np.percentile(b,[2.5,97.5])))
# severe detection
sv=a>=30;al={}
for S in [set(x) for k in range(5) for x in itertools.combinations("SAEC",k)]: al[frozenset(S)]=((W["W:"+"+".join(g for g in "SAEC" if g in S)].values>=30)[sv].mean()+(W["W:"+"+".join(g for g in "SAEC" if g in S)].values<30)[~sv].mean())/2 if S else .5
for g in "SAEC":
    o=[x for x in "SAEC" if x!=g];print("severe detection, balanced accuracy gain",g,round(sum(F(k)*F(3-k)/F(4)*(al[frozenset(T)|{g}]-al[frozenset(T)]) for k in range(4) for T in itertools.combinations(o,k)),3))
print("== selective accuracy: keep the nights with the smallest chance of a wrong class")
Z=pd.read_parquet("proj/results/v4/decide_dist.parquet")
for s in(FULL,"R","W:A+E+C"):
    z=Z[Z.scen==s];d=np.min([abs(np.sqrt(z.pt)-np.sqrt(t))/((np.sqrt(z.hi)-np.sqrt(z.lo))/3.3) for t in(5,15,30)],0);d=np.asarray(d);o=np.argsort(-d);k=np.asarray(cl(z.pt)==cl(z.ahi))[o];print(s,{f"{q}%":round(100*k[:int(len(k)*q/100)].mean(),1) for q in(100,90,80,70,60,50)})
print("== paired tests, Holm")
O=pickle.load(open("proj/results/eval3_mgh_1-2.pkl","rb"));RB=pickle.load(open("proj/results/v4/robust.pkl","rb"));H=pickle.load(open("proj/results/v4/decide.pkl","rb"))[0]
def bp(x,y,s,c,w=False):
    x,y=x.loc[s],y.loc[s];g=(x[c].astype(float)-y[c].astype(float)).values;p=(x.ahi.values>=15).astype(float) if w else np.ones(len(g));ix=np.random.default_rng(11).integers(0,len(g),(10000,len(g)));t=(g[ix]*p[ix]).sum(1)/p[ix].sum(1);e=(g*p).sum()/p.sum();return e,*np.percentile(t,[2.5,97.5]),max(2*min((t<=0).mean(),(t>=0).mean()),1e-4),e/(g[p>0].std()+1e-12)
T=[]
fh=H["hours","4 h"]
for s in("R","M"):
    for c,w in(("miss",True),("rep",False)): T.append((f"robust vs 4 h, {s}, {c}",*bp(RB["robust"],fh,s,c,w)));T.append((f"two-part vs 4 h, {s}, {c}",*bp(RB["two-part"],fh,s,c,w)))
for s in("R","M","MNAR-ev","S3-most","W:A+E+C"): T.append((f"robust vs two-part, {s}, coverage",*bp(RB["robust"],RB["two-part"],s,"cov")))
T.append(("two-part vs plain, SpO2 lost, missed",*bp(O["two",.1],O["ign",.1],"W:A+E+C","miss",True)));T=pd.DataFrame(T,columns=["comparison","diff","lo","hi","p","effect_d"]).sort_values("p").reset_index(drop=True);m=len(T);T["p_holm"]=np.minimum(np.maximum.accumulate(T.p*(m-np.arange(m))),1);T.to_csv("proj/results/v4/paired_tests.csv",index=False);print(T.round(4).to_string())
# size
import torch;from net2 import *;n=Net2();h=96;L=sum(p.numel() for p in n.parameters());E=900;S=E*30;mac=S/2*19*48*7+S/6*48*48*7+S/6*48*48*5+E*48*96*5+E*(56*128+128*96)+E*240*96+E*2*(3*(96*96+96*96)+3*(192*96+96*96))+E*192*2;print("parameters",L,"million multiply-adds per 7.5-h night %.0f"%(mac/1e6))
