"""Corrected pipeline: training folds k+2..k+4, calibration fold k+1, test fold k; scaling from the training folds only. usage: cvr.py FOLD SEED"""
import sys;sys.path.insert(0,"proj/src");from cv import *;import net2
def tr(k): return [(k+j)%5 for j in(2,3,4)]
def norm(k,ps=None,f=None):
    p_=f"proj/results/v7/norm{k}.npz"
    if not os.path.exists(p_):
        A=np.concatenate([load(p)["X"][::7,CUR] for p,g in zip(ps,f) if g in tr(k)]);m=np.nanmedian(A,0);s=np.nanpercentile(A,84,axis=0)-np.nanpercentile(A,16,axis=0);s=np.where(s<1e-3,np.nanstd(A,0)+1e-3,s/2);np.savez(p_,mu=m,sd=s)
    return np.load(p_)
if __name__=="__main__":
    torch.set_num_threads(1);k,s=int(sys.argv[1]),int(sys.argv[2]);ps,f=folds();q=norm(k,ps,f);o=np.load
    net2.np=type("N",(),{"__getattr__":lambda z,a:(lambda p,*x,**y:q if str(p).endswith("gru_norm.npz") else o(p,*x,**y)) if a=="load" else getattr(np,a)})()
    train(f"cvr{k}_{s}",100*s+k,[p for p,g in zip(ps,f) if g in tr(k)],[],**KW)
