"""Real sensor dropout from bedside monitors: MIMIC-IV Waveform Database demo (0.1.0). A minute counts as lost for a sensor when it gave no value
while another sensor did. Windows of 8 h. Saved as (windows, 480 min, SpO2/RR/HR) with the patient's file index."""
import numpy as np,pandas as pd,glob
C={"S":["SpO2 [%]"],"R":["RR [rpm]"],"H":["HR [bpm]","btbHR [bpm]"]};W=[];I=[]
for i,f in enumerate(sorted(glob.glob("proj/data/mimic/*.gz"))):
    h=pd.read_csv(f,nrows=0).columns
    if not all(any(c in h for c in v) for v in C.values()): continue      # sensor never attached: not a loss
    d=pd.read_csv(f,usecols=lambda c:c=="time" or any(c in v for v in C.values()),low_memory=False);m=((d.time-d.time.min())/999.52/60).astype(int).values;n=m.max()+1;a=np.zeros((n,3),bool)
    for j,v in enumerate(C.values()):
        ok=np.zeros(len(d),bool)
        for c in v:
            if c in d: ok|=pd.to_numeric(d[c],errors="coerce").notna().values
        a[np.unique(m[ok]),j]=True
    a=a[a.any(1)]                                            # patient connected
    for k in range(0,len(a)-479,480): W.append(a[k:k+480]);I.append(i)
W=np.array(W);I=np.array(I);np.savez("proj/results/mimic_loss.npz",W=W,I=I)
l=1-W.mean(1);print("windows",len(W),"patients",len(np.unique(I)))
for j,s in enumerate(("SpO2","RR","HR")): print(s,"median lost %.3f p90 %.3f"%(np.median(l[:,j]),np.percentile(l[:,j],90)),"share of windows >5%%: %.2f >10%%: %.2f >50%%: %.2f"%tuple((l[:,j]>x).mean() for x in(.05,.1,.5)))
an=(l>.1).any(1);print("any sensor >10%:",an.mean().round(3),an.sum(),"from patients",len(np.unique(I[an])))
g=[];
for w in W:
    x=np.diff(np.r_[1,w[:,0].astype(int),1]);s=np.where(x==-1)[0];e=np.where(x==1)[0];g+=list(e-s)
g=np.array(g);print("SpO2 gaps",len(g),"median min",np.median(g),"p90",np.percentile(g,90),"share returning before window end: see gaps per window",round(len(g)/len(W),1))
