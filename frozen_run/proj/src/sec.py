"""1-Hz inputs per sensor for the convolutional front end. Each channel uses only its own sensor."""
import sys;sys.path.insert(0,"proj/src");import numpy as np,os,glob
from scipy import ndimage,signal
from features import breath
CH=dict(S=3,A=3,E=6,C=3);OW=np.repeat(np.arange(4),[3,3,6,3])
def sec(d):
    m=int(d["dur"])//30*30;o=[]
    s=d["spo2"][:m].astype(float);bad=(s<50)|(s>100.5);bad|=np.abs(np.r_[0,np.diff(s)])>4;g=np.where(~bad)[0]
    if len(g)>600:
        x=np.interp(np.arange(m),g,s[g]);b=ndimage.percentile_filter(x,90,size=181);o+=[(b-x)/4,np.r_[0,np.diff(ndimage.uniform_filter1d(x,3))],(x-95)/4]
    else:o+=[np.zeros(m)]*3
    def amp(x):
        e,b,f=breath(x,m);n=len(e);f=f.reshape(n,8);q=np.sqrt((f**2).mean(1))
        sd=np.median(np.abs(f))+1e-9;return [np.clip(e,0,2.5)-1,np.clip(np.log(np.maximum(b,.02)),-3,3)/2,np.clip(q/(ndimage.percentile_filter(q,70,size=301)+.05*sd+1e-9),0,2.5)-1],f
    a,_=amp(d["flow"]);o+=a;c1,f1=amp(d["chest"]);c2,f2=amp(d["abd"])
    w=6;z=lambda x:ndimage.uniform_filter1d(x,w);p=lambda a,b:z((a*b).mean(1));xc=p(f1,f2)/np.sqrt(np.maximum(p(f1,f1)*p(f2,f2),1e-18))
    n=len(xc);su=f1/(np.median(np.abs(f1))+1e-9)+f2/(np.median(np.abs(f2))+1e-9);q=np.sqrt((su**2).mean(1));q=ndimage.uniform_filter1d(q,3)
    o+=[c1[0],c2[0],xc,c1[1],c2[1],np.clip(q/(ndimage.percentile_filter(q,70,size=301)+1e-9),0,2.5)-1]
    h=d["hr"][:2*m].astype(float);r=d["ramp"][:2*m].astype(float);g=np.where(~np.isnan(h))[0]
    if len(g)>1200:
        t=np.arange(2*m);h=np.interp(t,g,h[g]);r=np.interp(t,g,r[g]);dv=h-ndimage.percentile_filter(h[::2],50,size=301).repeat(2);an=r/(ndimage.uniform_filter1d(r,601)+1e-9);hp=an-ndimage.uniform_filter1d(an,9)
        o+=[np.clip(dv[::2]/10,-3,3),np.clip((an-1)*4,-3,3)[::2],np.clip(ndimage.uniform_filter1d(np.abs(hp),5)[::2]*20,0,3)]
    else:o+=[np.zeros(m)]*3
    return np.clip(np.nan_to_num(np.stack(o,1)),-8,8).astype(np.float16)
def run(a):
    p,q=a
    if not os.path.exists(q): np.save(q,sec(np.load(p)))
if __name__=="__main__":
    from multiprocessing import Pool
    for k in("mgh","ucd"):
        os.makedirs(f"proj/sec/{k}",exist_ok=True)
        with Pool(2) as P:
            for _ in P.imap_unordered(run,[(p,p.replace("/data/","/sec/")[:-1].replace(".np",".npy")) for p in sorted(glob.glob(f"./proj/data/{k}/*.npz"))]):pass
