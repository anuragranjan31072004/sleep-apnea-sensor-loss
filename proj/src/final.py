"""Frozen analysis. usage: final.py EVAL_SPLIT  (calib is used only for development by split-half; test/ucd run once)"""
import sys,json;sys.path.insert(0,"proj/src");from night import *; from sklearn.metrics import cohen_kappa_score
FULL="W:S+A+E+C"; GN="SAEC"
def loadn(sp):
    f={"tune":"tune_calib","calib":"tune_calib","test":"test_ucd","ucd":"test_ucd"}[sp]; D=pd.concat([pd.read_parquet(f"proj/results/nights_{f}.parquet"),pd.read_parquet(f"proj/results/nights_ded_{f}.parquet"),pd.read_parquet(f"proj/results/nights_gru_{f}.parquet")],ignore_index=True)
    D=D[D.split==sp].copy(); D["A0"]=D.e/D.s; D["sv"]=np.digitize(D.ahi,[5,15,30]); return D
def grp(d): return np.where(d.scen=="R",0,np.where(d.scen.str.startswith("W"),1,2))
def mixw(d): return 1/d.assign(k=grp(d)).groupby(["id","k"]).id.transform("size").values
def ceilmask(d):
    s=np.array(["+".join(g for g,x in zip(GN,r) if x<=0) for r in d[L].values]); return np.array(["W:"+x if x else FULL for x in s])
def met(a,h):
    b=np.polyfit(a,h,1)[0]; c=np.corrcoef(a,h)[0,1]; sa,sh=np.digitize(a,[5,15,30]),np.digitize(h,[5,15,30])
    o=dict(MAE=np.abs(a-h).mean(),bias=(h-a).mean(),R2=c*c,slope=b,acc4=(sa==sh).mean(),within1=(abs(sa-sh)<=1).mean(),kappa=cohen_kappa_score(sa,sh,weights="quadratic"),sens15=((a>=15)&(h>=15)).sum()/(a>=15).sum(),spec15=((a<15)&(h<15)).sum()/(a<15).sum(),under=((a>=15)&(h<15)).sum()/(a>=15).sum())
    for k in range(4): o[f"b{k}"]=(h-a)[sa==k].mean() if (sa==k).any() else np.nan
    return o
def boot(ids,fn,B=2000,seed=7):
    """patient bootstrap; fn(weights per patient) -> dict"""
    r=np.random.default_rng(seed); n=len(ids); return pd.DataFrame([fn(np.bincount(r.integers(0,n,n),minlength=n)) for _ in range(B)])
def ci(x): return [float(np.nanpercentile(x,2.5)),float(np.nanpercentile(x,97.5))]
class Report:
    def __init__(s,meth):
        T,C=loadn("tune"),loadn("calib"); T,C=T[T.meth==meth],C[C.meth==meth]; s.meth=meth
        s.aw=fit(T,mixw(T)); s.ag=fit(T[T.scen==FULL],np.ones((T.scen==FULL).sum()),False); s.C=C; s.q={}
    def quant(s,alpha):
        if alpha not in s.q:
            C=s.C; Q=dict(aw=conformal(s.aw,C[C.scen=="R"],alpha),ag=conformal(s.ag,C[C.scen==FULL],alpha)); Q["mm"]={m:conformal(s.ag,g,alpha) for m,g in C[C.scen.str.startswith("W")].groupby("scen")}; s.q[alpha]=Q
        return s.q[alpha]
    def apply(s,d,alpha=.1):
        Q=s.quant(alpha); d=d.copy(); d["lo_ag"],d["hi_ag"],d["pt0"]=interval(s.ag,Q["ag"],d); d["lo_aw"],d["hi_aw"],d["pt"]=interval(s.aw,Q["aw"],d)
        if "d_mm" not in d: d["cm"]=ceilmask(d)
        W=d[["id","cm"]].merge(s.W[["id","scen","A0"]].rename(columns=dict(scen="cm")),on=["id","cm"],how="left"); z=d.copy(); z["A0"]=W.A0.values
        lo,hi,p=np.empty(len(d)),np.empty(len(d)),np.empty(len(d))
        for m in d.cm.unique():
            i=(d.cm==m).values; lo[i],hi[i],p[i]=interval(s.ag,Q["mm"][m],z[i])
        d["lo_mm"],d["hi_mm"]=lo,hi; return d
def run(sp,meth="gru_drop_ens",B=2000,dev=None):
    R=Report(meth); E=loadn(sp); 
    if dev is not None:      # split-half development inside calibration
        ids=np.array(sorted(E.id.unique())); g=np.random.default_rng(dev).permutation(ids); R.C=R.C[R.C.id.isin(g[:len(g)//2])]; E=E[E.id.isin(g[len(g)//2:])]
    out={}; ids=np.array(sorted(E.id.unique())); ix={k:i for i,k in enumerate(ids)}
    # A. point performance, five ways of handling a lost sensor
    P=[]
    for m,g in E[E.scen.str.startswith("W")].groupby(["meth","scen"]): P.append(dict(meth=m[0],scen=m[1],**met(g.ahi.values,g.A0.values)))
    for m,g in E[E.scen=="R"].groupby("meth"):
        q=[met(z.ahi.values,z.A0.values) for _,z in g.groupby("rep")]; P.append(dict(meth=m,scen="R",n=len(g),**pd.DataFrame(q).mean()))
    out["point"]=pd.DataFrame(P)
    D=E[E.meth==meth]; R.W=D[D.scen.str.startswith("W")]; Z=R.apply(D); out["Z"]=Z; out["R"]=R; out["ids"]=ids
    return out
def decide(Z,Rep,rule):
    """returns code: 1 = reported AHI>=15, 0 = reported <15, 2 = repeat the test"""
    if rule=="point": return (Z.A0>=15).astype(int).values
    if rule=="4h":
        ok=np.minimum(1-Z.l0,1-Z.l1)*Z.trt>=4; return np.where(ok,(Z.A0>=15).astype(int),2)
    k=dict(ag="ag",mm="mm",aw="aw")[rule]; p=Z.pt.values if k=="aw" else Z.pt0.values
    hi,lo=Z["hi_"+k].values,Z["lo_"+k].values
    return np.where(p>=15,1,np.where(hi<15,0,2))
def dstat(Z,c):
    a=Z.ahi.values>=15; w=1/Z.groupby("id").id.transform("size").values
    return dict(missed=(w*(a&(c==0))).sum()/(w*a).sum(),repeat=(w*(c==2)).sum()/w.sum(),false_pos=(w*(~a&(c==1))).sum()/(w*~a).sum(),npv=(w*(~a&(c==0))).sum()/max((w*(c==0)).sum(),1e-9))
