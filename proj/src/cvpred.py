"""Out-of-fold night sums for all patients (cvpred.py mgh SEEDS), or all-fold ensemble on another site (cvpred.py ucd|ipa|apecg SEEDS)."""
import sys;sys.path.insert(0,"proj/src");from cv import *;from common import name;import pandas as pd
def scen(n,nm,R):
    r=np.random.default_rng([ord(c) for c in nm]);o=[("W:"+name(m),whole(n,m),0) for m in MASKS]
    for t in(.25,.5,.75): a=np.ones((n,4),bool);a[int(t*n):,0]=False;o.append((f"P:S:{t}",a,0))
    return o+[("R",rand_loss(n,r),k) for k in range(R)]
MM=np.load("proj/results/mimic_loss.npz");_l=1-MM["W"].mean(1);MW=MM["W"][(_l>.1).any(1)];MI=MM["I"][(_l>.1).any(1)]
def mimic(n,nm,R=5):
    """real dropout: SpO2 from SpO2, effort from respiration, heart from ECG of one monitored patient; airflow from the respiration of another"""
    r=np.random.default_rng([ord(c) for c in nm]+[44]);o=[];t=np.minimum(np.arange(n)*480//max(n,1),479)
    for k in range(R):
        i=r.integers(len(MW));j=r.choice(np.where(MI!=MI[i])[0]);a=np.stack([MW[i][t,0],MW[j][t,1],MW[i][t,1],MW[i][t,2]],1);o.append(("M",a,k))
    return o
class NetR(nn.Module):
    def __init__(s,k,sd_):
        super().__init__();s.n=Net2();s.n.load_state_dict(torch.load(f"proj/models/cvr{k}_{sd_}.pt"));q=np.load(f"proj/models/norm{k}.npz");s.mu=torch.tensor(q["mu"]);s.sd=torch.tensor(q["sd"]);s.own=torch.tensor(OWN)
    def forward(s,x,m,z):
        ok=(x>-9998)&(m[...,s.own]>0);return s.n((((x.double()-s.mu)/s.sd).clamp(-6,6)*ok).float(),m,z)
def nets(ks,ss):
    o=[]
    for k in ks:
        for s in ss: n=NetR(k,s);n.eval();o.append(n)
    return o
def sums(l,SC,N):
    e=[]
    with torch.no_grad():
        for i in range(0,len(SC),10):
            X,M,Z,Y,S,W,A=bat([l]*len(SC[i:i+10]),[a for _,a,_ in SC[i:i+10]]);q=[t(X,M,Z) for t in N];e.append(torch.stack([torch.stack([(nn.functional.softplus(z[...,0])+1e-4).sum(1) for z in q]),torch.stack([torch.sigmoid(z[...,1]).sum(1)/120 for z in q])],-1).numpy())
    return np.concatenate(e,1)            # nets, scenarios, (events, sleep)
def rows(l,SC,N,**kw):
    q=sums(l,SC,N).mean(0);n=len(l[0]);return [dict(id=l[6],ahi=l[5],tst=l[7],trt=n/120,scen=s,rep=k,e=float(a),s=float(b),**{f"l{g}":float(1-av[:,g].mean()) for g in range(4)},**kw) for (s,av,k),(a,b) in zip(SC,q)]
def job(a):
    p,k,site=a;l=night(p,mu,sd);n=len(l[0]);ex={}
    if site=="apecg":
        z=np.load(p);ex=dict(sub=str(z["sub"]),full=bool(z["full"]));SC=scen(n,l[6],10) if z["full"] else [("W:C",whole(n,(0,0,0,1)),0)]
    else: SC=scen(n,l[6],10) if site!='mgh' else [x for x in scen(n,l[6],10) if x[0][0]!='P']+(mimic(n,l[6]) if sys.argv[4]=='test' else [])
    return rows(l,SC,NN[k],**ex,fold=k)
mu=sd=None
if __name__=="__main__":
    torch.set_num_threads(int(os.environ.get("TH","2")));site=sys.argv[1];ss=[int(x) for x in sys.argv[2].split(",")];t=time.time();R=[]
    if site=="mgh":
        ps,f=folds();ks=[int(x) for x in sys.argv[3]];NN={k:nets([k],ss) for k in ks};J=[(p,k,site) for p,g in zip(ps,f) for k in ks if g==(k if sys.argv[4]=="test" else (k+1)%5)]
    else: NN={9:nets(range(5),ss)};J=[(p,9,site) for p in sorted(glob.glob(f"proj/feat/{site}/*.npz"))]
    for i,a in enumerate(J):
        R+=job(a)
        if i%100==0:print(i,round(time.time()-t),flush=True)
    pd.DataFrame(R).to_parquet(f"proj/results/part_{sys.argv[4]}_{sys.argv[3]}.parquet" if site=="mgh" else f"proj/results/cvn_{site}_1-2.parquet");print("done",len(J),round(time.time()-t))
