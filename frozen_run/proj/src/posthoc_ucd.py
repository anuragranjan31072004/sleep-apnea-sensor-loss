"""POST HOC (added after the external test was seen): leave-one-patient-out local recalibration at the second hospital."""
import sys;sys.path.insert(0,"proj/src");from final import *;import pickle
o=run("ucd");R=o["R"];Z=o["Z"];out=[]
for i in o["ids"]:
    c=Z[Z.id!=i];t=Z[Z.id==i];q=conformal(R.aw,c[c.scen=="R"],.1);lo,hi,p=interval(R.aw,q,t);out.append(t.assign(lo=lo,hi=hi,p2=p))
P=pd.concat(out);P["cov"]=(P.lo<=P.ahi)&(P.ahi<=P.hi);P["w"]=P.hi-P.lo
for s in(FULL,"R","W:A+E+C"):
    g=P[P.scen==s];print(s,g["cov"].mean().round(3),g.w.mean().round(1),"missed",((g.ahi>=15)&(g.p2<15)&(g.hi<15)).sum()/(g.ahi>=15).sum(),"repeat",((g.p2<15)&(g.hi>=15)).mean())
import torch,time;from gru import *
n=Net();n.eval();print("params",sum(p.numel() for p in n.parameters()));x=torch.zeros(1,900,len(CUR));m=torch.ones(1,900,4);torch.set_num_threads(1)
t=time.time()
with torch.no_grad():
    for _ in range(20): n(x,m)
print("s/night 1 net 1 thread",(time.time()-t)/20)
import json;S=json.load(open("proj/results/split.json"))["split"];import csv,urllib.request
A={r["Record"]:(r["Sex"],r["Age"]) for r in csv.DictReader(urllib.request.urlopen("https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/age-sex.csv").read().decode().splitlines())}
for k in("train","tune","calib","test"):
    i=[p.split("/")[-1][:-4] for p in S[k]];ag=np.array([float(A[j][1]) for j in i if A[j][1] not in("","nan")]);sx=np.array([A[j][0] for j in i]);d=[np.load(p) for p in S[k]];h=np.array([float(x["ahi"]) for x in d]);ts=np.array([float(x["tst"]) for x in d]);print(k,len(i),"age",ag.mean().round(1),ag.std().round(1),"male",(sx=="M").mean().round(3),"AHI med IQR",np.percentile(h,[50,25,75]).round(1),"TST",ts.mean().round(1),"epochs",sum(int(x["scored"].sum()) for x in d))
