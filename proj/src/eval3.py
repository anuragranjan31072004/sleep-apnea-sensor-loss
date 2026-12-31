"""Final evaluation of the second version: cross-validated on all patients, then at three other sites. usage: eval3.py SEEDS"""
import sys;sys.path.insert(0,"proj/src");from final import *;import local as lo,pickle
SD=sys.argv[1] if len(sys.argv)>1 else "1"
def af(d): d=d.copy();d["A0"]=d.e/d.s;d["AF"]=d.id.map(d[d.scen==FULL].set_index("id").A0);return d
def rd(s): return af(pd.read_parquet(f"proj/results/cvn_{s}_{SD}.parquet"))
CALT=None
def KD(k):
    """calibration fold of outer fold k: estimates from the networks of fold k, which never saw these patients. k=99: all out-of-fold estimates, for other hospitals"""
    global CALT
    if k==99:return rd("mgh")
    if CALT is None:CALT=rd("cal")
    return CALT[CALT.fold==k]
def halves(K):
    i=np.random.default_rng(2030).permutation(sorted(K.id.unique()));a=set(i[:int(round(.4*len(i)))]);q=K.id.isin(a);return K[q],K[~q]
def per(Z,l,h,m,c=None):
    a=Z.ahi.values;c=np.where(m>=15,1,np.where(h<15,0,2)) if c is None else c
    return pd.DataFrame(dict(id=Z.id.values,scen=Z.scen.values,ahi=a,ae=abs(m-a),bias=m-a,cov=(l<=a)&(a<=h),width=h-l,miss=c==0,rep=c==2,fp=c==1)).groupby(["scen","id"]).mean()
def summ(q,s,B=2000,cl=None):
    g=q.loc[s];n=len(g);r=np.random.default_rng(7);ix=np.vstack([np.arange(n),r.integers(0,n,(B,n))]);p=g.ahi.values>=15;o={}
    for c in("ae","bias","cov","width","rep"): x=g[c].values.astype(float)[ix].mean(1);o[c]=(x[0],*np.percentile(x[1:],[2.5,97.5])) if B else x[0]
    for c,w in(("miss",p),("fp",~p)): v=g[c].values.astype(float);x=(v[ix]*w[ix]).sum(1)/np.maximum(w[ix].sum(1),1);o[c]=(x[0],*np.percentile(x[1:],[2.5,97.5]))
    return o
def diff(a,b,s,col,w=None):
    x,y=a.loc[s],b.loc[s];g=(x[col]-y[col]).values.astype(float);p=np.ones(len(x)) if w is None else (x.ahi.values>=15).astype(float);ix=np.random.default_rng(7).integers(0,len(g),(2000,len(g)));d=(g[ix]*p[ix]).sum(1)/p[ix].sum(1);return (g*p).sum()/p.sum(),*np.percentile(d,[2.5,97.5])
class Src:
    """everything learned at the first hospital from the patients in K"""
    def __init__(s,K):
        K=K[K.scen!="M"];s.K,s.Q=halves(K);K=s.K;s.ps=lo.fit_loss(K,mixw(K));s.F=K[K.scen==FULL];s.base=lo.fit_base(s.F);s.ag=fit(s.F,np.ones(len(s.F)),False);s.C=s.Q[s.Q.scen=="R"];s.W=s.Q[s.Q.scen.str.startswith("W")];s.FC=s.Q[s.Q.scen==FULL]
    def two(s,E,al=.1,base=None,p=None): return lo.interval(base or s.base,s.ps if p is None else p,lo.quant(s.base,s.ps,s.C,al),E)
    def ign(s,E,al=.1): return interval(s.ag,conformal(s.ag,s.FC,al),E)
    def msk(s,E,al=.1):
        cm=ceilmask(E);w=E[["id"]].assign(scen=cm).merge(s.WE[["id","scen","A0"]],on=["id","scen"],how="left");z=E.copy();z["A0"]=w.A0.values;l,h,p=(np.empty(len(E)) for _ in range(3))
        for m in np.unique(cm): i=cm==m;l[i],h[i],p[i]=interval(s.ag,conformal(s.ag,s.W[s.W.scen==m],al),z[i])
        return l,h,p
def r4(E,pt): return np.where(np.minimum(1-E.l0,1-E.l1)*E.trt>=4,(pt>=15).astype(int),2)
if __name__=="__main__":
    D=rd("mgh");O={};AL=(.02,.05,.1,.2,.3);parts={}
    S=json.load(open("proj/results/split.json"))["split"];dev={p.split("/")[-1][:-4] for k in("train","tune") for p in S[k]};ho={p.split("/")[-1][:-4] for k in("calib","test") for p in S[k]}
    for k in sorted(D.fold.unique()):
        s=Src(KD(k));E=D[D.fold==k];s.WE=E[E.scen.str.startswith("W")]
        for a in AL: parts.setdefault(("two",a),[]).append(per(E,*s.two(E,a)));parts.setdefault(("ign",a),[]).append(per(E,*s.ign(E,a)))
        parts.setdefault(("msk",.1),[]).append(per(E,*s.msk(E)))
        A=E.A0.values;z=np.zeros(len(E));parts.setdefault(("raw",0),[]).append(per(E,z,z,A,(A>=15).astype(int)));parts.setdefault(("4h",0),[]).append(per(E,z,z,A,r4(E,A)))
        parts.setdefault("pt",[]).append(E.assign(pt=s.two(E)[2]))
    for k,v in parts.items(): O[k]=pd.concat(v) if k=="pt" else pd.concat(v).sort_index()
    P=O["pt"]
    print("patients",P.id.nunique())
    for nm,g in(("development",dev),("held-out 400",ho),("all",dev|ho)):
        for s_ in(FULL,"W:S+E+C","W:S+A+C","W:S+A+E","W:A+E+C","W:C","R"):
            z=P[P.scen.eq(s_)&P.id.isin(g)];f=lambda c:pd.DataFrame([met(q.ahi.values,q[c].values) for _,q in z.groupby("rep")]).mean();a,b=f("A0"),f("pt");print(nm,s_,"raw MAE %.2f acc %.3f k %.3f R2 %.3f within1 %.3f | calibrated MAE %.2f acc %.3f k %.3f"%(a.MAE,a.acc4,a.kappa,a.R2,a.within1,b.MAE,b.acc4,b.kappa))
    for k in O:
        if k=="pt":continue
        for s_ in(FULL,"W:A+E+C","R","M"):
            o=summ(O[k],s_,500);print(k,s_," ".join(f"{a} {x[0]:.3f}[{x[1]:.3f},{x[2]:.3f}]" for a,x in o.items() if a in("cov","width","miss","rep","fp")))
    pickle.dump(O,open(f"proj/results/eval3_mgh_{SD}.pkl","wb"))
