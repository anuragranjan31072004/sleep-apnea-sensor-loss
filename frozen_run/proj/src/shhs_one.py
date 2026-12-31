"""The single openly available SHHS home night (PhysioNet shhpsgdb, record 0000) through the frozen pipeline."""
import sys,os;sys.path.insert(0,"proj/src");A_=sys.argv;sys.argv=["x","1-2"]
from cvpred import *;from features import feats,G;from sec import sec;from extract import hr_from_ecg;from scipy import signal;import wfdb,warnings;warnings.filterwarnings("ignore")
P="./shhs/0000";r=wfdb.rdrecord(P,smooth_frames=False);x={n:np.asarray(v,float) for n,v in zip(r.sig_name,r.e_p_signal)};m=r.sig_len
d=dict(dur=m,spo2=np.nan_to_num(x["SaO2"]).astype(np.float32));print("SpO2 median",np.median(d["spo2"]),"below 50:",(d["spo2"]<50).mean())
for k,n in(("flow","AIRFLOW"),("chest","THOR RES"),("abd","ABDO RES")):d[k]=signal.resample_poly(np.nan_to_num(x[n]),4,5).astype(np.float32)[:m*8]
d["hr"],d["ramp"]=hr_from_ecg(np.nan_to_num(x["ECG"]),250,2*m)
h=wfdb.rdann(P,"hypn");S=np.full(m//30,-1);cd={"W":0,"1":1,"2":2,"3":3,"4":3,"R":4}
# "sleep stage for the following 30-second epoch"
for t,a in zip(h.sample,h.aux_note):
    i=int(t//30)
    if i<len(S) and a.strip("\x00 ") in cd:S[i]=cd[a.strip("\x00 ")]
e=wfdb.rdann(P,"resp");ev=[]
for t,a in zip(e.sample,e.aux_note):
    q=a.strip("\x00").split();mi,s=q[-3].split(":");du=int(mi)*60+float(s);ev.append((float(t),float(t)+du,float(q[-2]),q[0]))
def ahi(f):
    i=np.array([int((a+b)/2//30) for a,b,ds,k in ev if f(ds,k)],int);i=i[i<len(S)];return (S[i]>0).sum()/((S>0).sum()/120)
A={"all marked events":ahi(lambda q,k:True),"apneas or hypopneas with a fall of 3% or more":ahi(lambda q,k:q>=3 or not k.startswith("Hyp")),"4% or more":ahi(lambda q,k:q>=4 or not k.startswith("Hyp"))};print({k:round(v,1) for k,v in A.items()},"sleep h",(S>0).sum()/120,"scored h",(S>=0).sum()/120)
d["stage"]=S;d["ev_t"]=np.array([(a,b) for a,b,_,_ in ev]);d["ev_k"]=np.array(["hypopnea"]*len(ev));F,V,y,sl,st=feats(d);X=[]
for g in G:
    f=F[g].astype(np.float32);f[~V[g]]=np.nan;z=np.full((len(f),2*f.shape[1]),np.nan,np.float32);X.append(np.concatenate([z,f,z,np.full((len(f),f.shape[1]),np.nan,np.float32)],1))
os.makedirs("proj/feat/shhs",exist_ok=True);os.makedirs("proj/sec/shhs",exist_ok=True);np.savez("proj/feat/shhs/0000.npz",X=np.concatenate(X,1),y=y,sl=sl,scored=st>=0,V=np.stack([V[k] for k in G],1),tst=(S>0).sum()/120,ahi=A["apneas or hypopneas with a fall of 3% or more"]);np.save("proj/sec/shhs/0000.npy",sec(d));print("valid",{g:round(float(V[g].mean()),3) for g in G})
import robust as rb;NN={9:nets(range(5),[1,2])};l=night("proj/feat/shhs/0000.npz",mu,sd);E=pd.DataFrame(rows(l,[("W:"+name(m),whole(len(l[0]),m),0) for m in MASKS],NN[9],fold=9));E["A0"]=E.e/E.s;E["AF"]=np.nan;s,C=rb.setup(99)
for n,(a,b,c) in(("two-part",s.two(E)),("stricter",rb.rint(s,C,E,.1))):print(n);print(pd.DataFrame(dict(sensors=E.scen,est=c.round(1),lo=a.round(1),hi=b.round(1))).iloc[[0,1,2,3,7,14]].to_string(index=False))
