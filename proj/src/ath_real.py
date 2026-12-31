"""Channel failures logged by the recording system at Athens (nothing simulated). Network on (a) the signal as recorded, (b) logged failures treated as lost, (c) our quality check, (d) both."""
import sys;sys.path.insert(0,"proj/src");sys.path.insert(0,"./psga");sys.argv=["x"];from faults import *;import datetime as dt;from ann import rd as rml;from scipy import signal;from extract import hr_from_ecg
E="./psga/";torch.set_num_threads(2);NN={9:nets(range(5),[1,2])};M={g:(lgb.Booster(model_str=s),th) for g,(s,th) in pickle.load(open("proj/models/quality.pkl","rb")).items()}
def raw(id_):
    g,dur,S,ev,cf,t=rml(f"{E}r/APNEA_RML/{id_}.rml");t0=dt.datetime.fromisoformat(re.search("<RecordingStart>(.*?)<",t)[1][:19]);seg=[(dt.datetime.fromisoformat(a[:19])-t0).total_seconds() for a in re.findall(r"<StartTime>(.*?)<",t)];m=int(dur);D={k:np.zeros(m*100) for k in("flow","chest","abd")};D["spo2"]=np.zeros(m);D["ecg"]=np.zeros(m*200)
    for p,s0 in zip(sorted(glob.glob(f"{E}e/{id_}*.npz")),seg):
        z=np.load(p);cal=json.loads(str(z["cal"]));L=len(z["spo2"]);a=int(s0);b=min(a+L,m)
        for k in D: pm,px,dm,dx,r=cal[k];D[k][a*r:b*r]=(z[k][:(b-a)*r].astype(np.float32)-dm)/(dx-dm)*(px-pm)+pm
    d=dict(dur=m,spo2=D["spo2"].astype(np.float32),**{k:signal.resample_poly(D[k],2,25).astype(np.float32)[:m*8] for k in("flow","chest","abd")});d["hr"],d["ramp"]=hr_from_ecg(D["ecg"],200,2*m);return d,ev,cf
import re
R=[];T=[];LEN=[]
ps=sorted(glob.glob("proj/feat/athens/*.npz"))
if __name__=="__main__":
    t=time.time()
    for i,p in enumerate(ps):
        z=np.load(p);id_=p.split("/")[-1][:-4];sc=z["scored"];n=len(sc);l=night(p,mu,sd);d,ev,cf=raw(id_);q=ql(d,n)
        bad={"flow":z["fail_flow"]>.5,"chest":z["fail_chest"]>.5,"abd":z["fail_abd"]>.5,"spo2":z["fail_spo2"]>.5,"ecg":z["fail_ecg"]>.5};lg=np.ones((n,4),bool);lg[:,0]=~bad["spo2"];lg[:,1]=~bad["flow"];lg[:,2]=~(bad["chest"]&bad["abd"]);lg[:,3]=~bad["ecg"]
        qc=np.stack([~(M[g][0].predict(q[g])>M[g][1]) for g in range(4)],1);both=lg&qc
        for a in(lg,qc,both): x=~a.any(1);a[x]=1        # never everything lost
        SC=[("as recorded",np.ones((sc.sum(),4),bool),0),("logged",lg[sc],0),("quality check",qc[sc],0),("logged+check",both[sc],0)]
        for r in rows(l,SC,NN[9]):r.update(f_flow=bad["flow"][sc].mean(),f_belt1=(bad["chest"]|bad["abd"])[sc].mean(),f_belt2=(bad["chest"]&bad["abd"])[sc].mean(),f_therm=(z["fail_therm"]>.5)[sc].mean(),f_spo2=bad["spo2"][sc].mean(),spo2_inv=1-z["V"][sc,0].mean());R.append(r)
        sl=z["sl"]>0;y=z["y"]
        for k in("flow","chest","abd"):
            f_=bad[k]&sc&sl;o=~bad[k]&sc&sl;T.append(dict(id=id_,sensor=k,ahi=float(z["ahi"]),n_f=f_.sum(),n_o=o.sum(),e_f=y[f_].sum(),e_o=y[o].sum(),wake_f=(bad[k]&sc&~sl).sum(),wake_o=(~bad[k]&sc&~sl).sum()))
        for c_,a,b,_ in cf:
            if c_ in("CanFlow","THO","ABD","SpO2"):LEN.append((c_,b-a,a/ (n*30)))
        if i%50==0:print(i,round(time.time()-t),flush=True)
    pd.DataFrame(R).to_parquet("proj/results/v5/ath_real.parquet");pd.DataFrame(T).to_csv("proj/results/v5/ath_fail_events.csv",index=False);pd.DataFrame(LEN,columns=["ch","sec","pos"]).to_csv("proj/results/v5/ath_fail_len.csv",index=False);print("done",round(time.time()-t))
