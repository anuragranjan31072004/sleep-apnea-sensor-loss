"""Further loss mechanisms on all 974 patients, fold networks. Events inside the lost part are known only to the simulator, never to the model.
MCAR  each sensor off for one random block of 3 h (prob 1/2 each, at least one sensor always on)
MAR   blocks placed where the heart signal shows most movement/arousal (observed, highest heart-rate variation)
MNAR-ev blocks placed on the 3 h with most scored events ; MNAR-qu on the 3 h with fewest
MNAR-sev failure probability rises with the true AHI: min(.95, AHI/30)
INT   intermittent: each sensor lost in many short gaps (5 min mean) for half of the night
S3-*  only oximetry lost for 3 h: random / most events / fewest events"""
import sys;sys.path.insert(0,"proj/src");a_=sys.argv;sys.argv=["x"];from cvpred import *
from scipy import ndimage
def block(v,k,hi=True):
    c=np.convolve(v,np.ones(k),"valid");return int(np.argmax(c) if hi else np.argmin(c))
def make(l,R=3):
    n=len(l[0]);y=l[2];r=np.random.default_rng([ord(c) for c in l[6]]+[77]);k=min(360,n//2);hrv=np.abs(l[4][:,:,12]).mean(1).astype(float);o=[]
    def fail(p=.5):
        f=r.random(4)<p
        if f.all():f[r.integers(4)]=False
        return np.where(f)[0]
    def put(st,gs): a=np.ones((n,4),bool);[a.__setitem__((slice(st,st+k),g),False) for g in gs];return a
    for q in range(R):
        g=fail();o+=[("MCAR",put(int(r.integers(0,n-k+1)),g),q),("MAR",put(block(hrv,k),g),q),("MNAR-ev",put(block(y,k),g),q),("MNAR-qu",put(block(y,k,False),g),q)]
        s=fail(min(.95,l[5]/30));a=np.ones((n,4),bool)
        for h in s:a[int(r.random()*n):,h]=False
        o.append(("MNAR-sev",a,q));a=np.ones((n,4),bool)
        for h in fail():
            on=True;t=0
            while t<n: d=int(r.exponential(10))+1;a[t:t+d,h]=on;on=not on;t+=d
        o.append(("INT",a,q));o.append(("S3-random",put(int(r.integers(0,n-k+1)),[0]),q))
    return o+[("S3-most",put(block(y,k),[0]),0),("S3-fewest",put(block(y,k,False),[0]),0)]
if __name__=="__main__":
    torch.set_num_threads(1);ps,f=folds();ks=[int(x) for x in a_[1]];NN={k:nets([k],[1,2]) for k in ks};R=[];t=time.time()
    for i,(p,k) in enumerate([(p,k) for p,g in zip(ps,f) for k in ks if g==(k if a_[2]=="test" else (k+1)%5)]):
        l=night(p,mu,sd);R+=rows(l,[x for x in make(l) if a_[2]=='test' or x[0] in('MCAR','INT','MAR','MNAR-ev')],NN[int(k)],fold=int(k))
        if i%200==0:print(i,round(time.time()-t),flush=True)
    pd.DataFrame(R).to_parquet(f"proj/results/v4/mnar_{a_[2]}_{a_[1]}.parquet");print("done",round(time.time()-t))
