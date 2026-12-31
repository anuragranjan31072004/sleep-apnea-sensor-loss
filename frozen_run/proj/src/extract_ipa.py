"""PSG-IPA: 5 patients, respiratory events scored by 12 technologists each."""
import sys;sys.path.insert(0,"proj/src");from extract import *;from features import feats,G;from sec import sec
P=B+"psg-ipa/1.0.0/Resp_events/"
os.makedirs("proj/feat/ipa",exist_ok=True);os.makedirs("proj/sec/ipa",exist_ok=True);A={}
def edf(b):
    ns=int(b[252:256]);nr=int(b[236:244]);rd=float(b[244:252]);f=lambda o,w:[b[256+ns*o+i*w:256+ns*o+(i+1)*w].decode("latin1").strip() for i in range(ns)]
    lab=f(0,16);pm=np.array(f(104,8),float);px=np.array(f(112,8),float);dm=np.array(f(120,8),float);dx=np.array(f(128,8),float);sp=np.array(f(216,8),int);raw=np.frombuffer(b,"<i2",offset=256+256*ns);nr=len(raw)//sp.sum();raw=raw[:nr*sp.sum()].reshape(nr,-1);o=np.r_[0,np.cumsum(sp)]
    return {l:((raw[:,o[i]:o[i+1]].ravel()-dm[i])/(dx[i]-dm[i])*(px[i]-pm[i])+pm[i],sp[i]/rd) for i,l in enumerate(lab)},int(nr*rd)
for s in range(1,6):
    c,m=edf(get(P+f"PSG/SN{s}_Respiration.edf"));d=dict(dur=m);x,fs=c["SaO2"];q=int(fs);d["spo2"]=np.median(x[:m*q].reshape(m,q),1).astype(np.float32)
    for k,n in(("flow","Resp nasal"),("abd","Resp abdomen"),("chest","Resp chest")): x,fs=c[n];d[k]=dec(x,int(fs),8)
    x,fs=c["ECG"];d["hr"],d["ramp"]=hr_from_ecg(x,int(fs),2*m);ah=[]
    for r in range(1,13):
        L=[l.split(",") for l in get(P+f"Annotations/manual/SN{s}_Respiration_manual_scorer{r}.txt").decode(errors="replace").splitlines()[1:]];st=[(float(l[2]),l[4].strip()) for l in L if "Sleep stage" in l[4]];ev=[(float(l[2]),float(l[2])+float(l[3])) for l in L if re.search("apnea|hypopnea",l[4],re.I)]
        stage=np.full(m//30,-1);cd=dict(W=0,N1=1,N2=2,N3=3,R=4)
        for t,z in st:
            i=int(t//30);
            if i<len(stage) and z.split()[-1] in cd:stage[i]=cd[z.split()[-1]]
        if r==1:d["stage"]=stage;d["ev_t"]=np.array(ev).reshape(-1,2);d["ev_k"]=np.array(["hypopnea"]*len(ev))
        i=np.array([(a+b)/2//30 for a,b in ev],int);i=i[(i>=0)&(i<len(stage))];ah.append((stage[i]>0).sum()/((stage>0).sum()/120))
    F,V,y,sl,st=feats(d);X=[]
    for g in G:
        f=F[g].astype(np.float32);f[~V[g]]=np.nan;z=np.full((len(f),2*f.shape[1]),np.nan,np.float32);X.append(np.concatenate([z,f,z,np.full((len(f),f.shape[1]),np.nan,np.float32)],1))
    np.savez(f"proj/feat/ipa/SN{s}.npz",X=np.concatenate(X,1),y=y,sl=sl,scored=st>=0,V=np.stack([V[g] for g in G],1),tst=sl.sum()/120,ahi=np.median(ah),ahi12=np.array(ah));np.save(f"proj/sec/ipa/SN{s}.npy",sec(d))
    print(s,"median",np.median(ah).round(1),"range",min(ah).__round__(1),max(ah).__round__(1),"classes",np.unique(np.digitize(ah,[5,15,30])),"spo2 med",np.median(d["spo2"]),"valid",{g:round(V[g].mean(),2) for g in G})
