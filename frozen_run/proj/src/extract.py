
"""Stream PhysioNet recordings, keep only the four home-test sensor groups at low rate.
SpO2 1 Hz | AIRFLOW, CHEST, ABD 8 Hz | instantaneous HR and R-amplitude 2 Hz | events, stages"""
import sys,os,re,time,tempfile,urllib.request,numpy as np
from scipy import signal
B="https://physionet-open.s3.amazonaws.com/"
def get(u,tries=6):
    for i in range(tries):
        try: return urllib.request.urlopen(u,timeout=180).read()
        except Exception as e:
            if i==tries-1: raise
            time.sleep(2**i)
def dec(x,fs,out):
    """anti-aliased decimation by block mean after low-pass"""
    q=int(round(fs/out)); n=len(x)//q
    if q==1: return x.astype(np.float32)
    sos=signal.butter(4,0.8*out/2,fs=fs,output="sos")
    x=signal.sosfiltfilt(sos,x.astype(np.float32)).astype(np.float32)
    return x[:n*q:q]
def hr_from_ecg(e,fs,n2):
    """energy detector with local adaptive threshold -> HR (bpm) and R amplitude at 2 Hz"""
    sos=signal.butter(3,[5,20],btype="band",fs=fs,output="sos")
    f=signal.sosfiltfilt(sos,e.astype(np.float32)).astype(np.float32)
    w=int(.12*fs); en=np.convolve(f*f,np.ones(w,np.float32)/w,"same")
    k=int(10*fs); nb=len(en)//k
    if nb<3: return np.full(n2,np.nan,np.float32),np.full(n2,np.nan,np.float32)
    loc=np.percentile(en[:nb*k].reshape(nb,k),98,axis=1); loc=signal.medfilt(loc,5)
    thr=np.interp(np.arange(len(en)),(np.arange(nb)+.5)*k,loc)*.35+1e-9
    p,_=signal.find_peaks(en,distance=int(.33*fs)); p=p[en[p]>thr[p]]
    if len(p)<100: return np.full(n2,np.nan,np.float32),np.full(n2,np.nan,np.float32)
    rr=np.diff(p)/fs; t=p[1:]/fs; med=signal.medfilt(rr,11)
    ok=(rr>.33)&(rr<2)&(np.abs(rr-med)<.25*med)
    amp=np.sqrt(en[p[1:]])
    g=np.arange(n2)/2.
    if ok.sum()<100: return np.full(n2,np.nan,np.float32),np.full(n2,np.nan,np.float32)
    h=np.interp(g,t[ok],60/rr[ok]); a=np.interp(g,t[ok],amp[ok])
    j=np.searchsorted(t[ok],g); L=t[ok][np.clip(j-1,0,ok.sum()-1)]; R=t[ok][np.clip(j,0,ok.sum()-1)]
    gap=(np.abs(g-L)>5)&(np.abs(R-g)>5); h[gap]=np.nan; a[gap]=np.nan
    return h.astype(np.float32),a.astype(np.float32)
def mgh(r):
    import wfdb
    out=f"proj/data/mgh/{r}.npz"
    if os.path.exists(out): return "skip"
    P=f"{B}challenge-2018/1.0.0/training/{r}/{r}"
    hea=get(P+".hea").decode().splitlines(); n=int(hea[0].split()[3]); fs=int(hea[0].split()[2])
    names=[l.split()[-1] for l in hea[1:14]]; assert names[8:]==["ABD","CHEST","AIRFLOW","SaO2","ECG"],names
    X=np.frombuffer(get(P+".mat"),np.int16,offset=24,count=13*n).reshape(n,13)
    sp=X[:,11].astype(np.float32); sp=(sp+32768)/655.35
    m=n//fs; sp=np.median(sp[:m*fs].reshape(m,fs)[:,::20],axis=1)
    d=dict(spo2=sp.astype(np.float32))
    for k,c in (("abd",8),("chest",9),("flow",10)): d[k]=dec(X[:,c],fs,8)
    d["hr"],d["ramp"]=hr_from_ecg(X[:,12],fs,2*m)
    with tempfile.TemporaryDirectory() as td:
        open(td+"/a.arousal","wb").write(get(P+".arousal")); a=wfdb.rdann(td+"/a","arousal")
    st=[(s/fs,x) for s,x in zip(a.sample,a.aux_note) if x in("W","N1","N2","N3","R")]
    ev=[];op={}
    for s,x in zip(a.sample,a.aux_note):
        x=x.strip("\x00")
        if x.startswith("(resp_"): op[x[1:]]=s/fs
        elif x.startswith("resp_") and x.endswith(")") and x[:-1] in op: ev.append((op.pop(x[:-1]),s/fs,x[5:-1]))
    code=dict(W=0,N1=1,N2=2,N3=3,R=4); stage=np.full(m//30,-1,np.int8)
    ts=np.array([t for t,_ in st]); cs=np.array([code[x] for _,x in st])
    if len(ts):
        j=np.searchsorted(ts,np.arange(m//30)*30+15)-1; stage[j>=0]=cs[j[j>=0]]
    np.savez_compressed(out,stage=stage,ev_t=np.array([[e[0],e[1]] for e in ev],np.float32).reshape(-1,2),ev_k=np.array([e[2] for e in ev],"U20"),dur=m,**d)
    return "ok"
def ucd(r):
    out=f"proj/data/ucd/{r}.npz"
    P=f"{B}ucddb/1.0.0/{r}"; b=get(P+".rec")
    H=b[:256]; ns=int(H[252:256]); nr=int(H[236:244]); rd=float(H[244:252]); st0=H[176:184].decode()
    f=lambda o,w:[b[256+ns*o+i*w:256+ns*o+(i+1)*w].decode("latin1").strip() for i in range(ns)]
    lab=f(0,16); pmin=np.array(f(104,8),float); pmax=np.array(f(112,8),float); dmin=np.array(f(120,8),float); dmax=np.array(f(128,8),float); spr=np.array(f(216,8),int)
    raw=np.frombuffer(b,np.int16,offset=256+256*ns); nr=len(raw)//spr.sum(); raw=raw[:nr*spr.sum()].reshape(nr,-1); off=np.r_[0,np.cumsum(spr)]
    def ch(nm):
        i=[l.lower() for l in lab].index(nm.lower()); fs=spr[i]/rd
        return (raw[:,off[i]:off[i+1]].ravel()-dmin[i])/(dmax[i]-dmin[i])*(pmax[i]-pmin[i])+pmin[i],fs
    m=int(nr*rd); x,fs=ch("SpO2"); q=int(fs); d=dict(spo2=np.median(x[:m*q].reshape(m,q),1).astype(np.float32))
    for k,nm in (("abd","abdo"),("chest","ribcage"),("flow","Flow")):
        x,fs=ch(nm); d[k]=dec(x,fs,8) if fs>8 else x.astype(np.float32); d[k+"_fs"]=fs
    x,fs=ch("ECG"); d["hr"],d["ramp"]=hr_from_ecg(x,fs,2*m)
    # stages: 0 W,1 REM,2 S1,3 S2,4 S3,5 S4
    s=np.array(get(P+"_stage.txt").decode().split(),int); mp={0:0,1:4,2:1,3:2,4:3,5:3}
    stage=np.full(m//30,-1,np.int8); k=min(len(s),m//30); stage[:k]=[mp.get(v,-1) for v in s[:k]]
    t0=sum(int(v)*w for v,w in zip(re.split("[.:]",st0),(3600,60,1)))
    ev=[]
    for l in get(P+"_respevt.txt").decode("latin1").splitlines():
        g=re.match(r"\s*(\d\d):(\d\d):(\d\d)\s+((?:HYP|APNEA)-\w+)\s+(?:\S+\s+)??(\d+)\s",l)
        if g:
            t=int(g[1])*3600+int(g[2])*60+int(g[3])-t0
            if t<-3600: t+=86400
            ev.append((t,t+int(g[5]),g[4]))
    np.savez_compressed(out,stage=stage,ev_t=np.array([[e[0],e[1]] for e in ev],np.float32).reshape(-1,2),ev_k=np.array([e[2] for e in ev],"U20"),dur=m,**d)
    return f"{m/3600:.1f}h ev{len(ev)} start{st0} labs{sorted(set(lab))[:3]} fs{fs}"
def safe(r):
    try: return r,mgh(r)
    except Exception as e: return r,repr(e)[:200]
if __name__=="__main__":
    from multiprocessing import Pool
    P="challenge-2018/1.0.0/training/"
    recs=[r.strip().strip("/") for r in get(B+P+"RECORDS").decode().split()]
    t=time.time(); n=0; bad=[]
    with Pool(4) as p:
        for r,x in p.imap_unordered(safe,recs):
            n+=1
            if x not in("ok","skip"): bad.append((r,x)); print(r,x,flush=True)
            if n%50==0: print(n,round(time.time()-t),"s",flush=True)
    print("done",n,len(bad))
