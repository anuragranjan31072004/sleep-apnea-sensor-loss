"""Apnea-ECG (Marburg): 70 ECG recordings, 8 of them also with airflow, belts and oximetry (the *r records)."""
import sys;sys.path.insert(0,"proj/src");from extract import *;from features import feats,G;from sec import sec;import re
P=B+"apnea-ecg/1.0.0/"; os.makedirs("proj/feat/apecg",exist_ok=True)
T={}
for l in get(P+"additional-information.txt").decode().splitlines():
    q=l.split()
    if q and re.fullmatch(r"[abcx]\d\d",q[0]): T[q[0]]=dict(ahi=float(q[7]),sub="_".join(q[8:12]),mins=int(q[1]))
def sig(r,ns): return np.frombuffer(get(P+r+".dat"),"<i2").reshape(-1,ns).astype(np.float32)
if __name__=="__main__":
    rows=[]
    for r,t in T.items():
        e=sig(r,1)[:,0]; m=len(e)//100; d=dict(dur=m); d["hr"],d["ramp"]=hr_from_ecg(e,100,2*m); z=np.zeros(8*m,np.float32); d.update(spo2=np.zeros(m,np.float32),chest=z,abd=z,flow=z)
        full=r in("a01","a02","a03","a04","b01","c01","c02","c03")
        if full:
            x=sig(r+"r",4); k=min(len(x)//100,m); 
            for c,n in((0,"chest"),(1,"abd"),(2,"flow")):
                y=x[:k*100,c]; f=signal.resample_poly(y-np.median(y),2,25).astype(np.float32); w=np.zeros(8*m,np.float32); w[:min(len(f),8*m)]=f[:8*m]; d[n]=w
            s=np.zeros(m,np.float32); s[:k]=np.median(x[:k*100,3].reshape(k,100),1); d["spo2"]=s; print(r,"spo2 pct",np.percentile(s[:k],[1,50,99]),"len",m,k)
        d["stage"]=np.ones(m//30,int); d["ev_t"]=np.zeros((0,2)); d["ev_k"]=[]
        F,V,_,sl,st=feats(d); X=[]
        for g in G:
            f=F[g].astype(np.float32); f[~V[g]]=np.nan; X.append(np.concatenate([np.full((len(f),2*f.shape[1]),np.nan,np.float32),f,np.full((len(f),3*f.shape[1]),np.nan,np.float32)],1))
        V=np.stack([V[g] for g in G],1); np.savez(f"proj/feat/apecg/{r}.npz",X=np.concatenate(X,1),y=np.zeros(len(st),np.float32),sl=sl,scored=np.ones(len(st),bool),V=V,tst=np.nan,ahi=t["ahi"],sub=t["sub"],full=full)
        os.makedirs("proj/sec/apecg",exist_ok=True); np.save(f"proj/sec/apecg/{r}.npy",sec(d))
        rows.append((r,t["ahi"],t["sub"],full,*V.mean(0).round(2)))
    import pandas as pd; q=pd.DataFrame(rows,columns="r ahi sub full S A E C".split()); print(q[q.full].to_string()); print("subjects",q["sub"].nunique(),"ECG valid min/median",q.C.min(),q.C.median()); print(q[q.C<.8])
