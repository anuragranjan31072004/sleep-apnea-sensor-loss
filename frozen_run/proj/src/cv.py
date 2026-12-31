"""Five-fold cross-validation over all 974 patients. usage: cv.py FOLD SEED"""
import sys;sys.path.insert(0,"proj/src");from net2 import *
def folds():
    S=json.load(open("proj/results/split.json"))["split"];ps=sorted(sum([S[k] for k in("train","tune","calib","test")],[]));a=np.array([float(np.load(p)["ahi"]) for p in ps]);r=np.random.default_rng(2028);o=np.argsort(a+1e-9*r.random(len(a)));f=np.empty(len(a),int)
    for i in range(0,len(o),5): f[o[i:i+5]]=r.permutation(5)[:len(o[i:i+5])]
    return ps,f
KW=dict(E=24,k=.1,full=.3)
if __name__=="__main__":
    torch.set_num_threads(1);k,s=int(sys.argv[1]),int(sys.argv[2]);ps,f=folds();TR=[p for p,g in zip(ps,f) if g!=k]
    train(f"cv{k}_{s}",100*s+k,TR,[],**KW)
