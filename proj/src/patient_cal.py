"""Patient-level conformal calibration as a sensitivity analysis (one pattern per patient; largest score per patient)."""
import sys;sys.path.insert(0,"proj/src");from robust import *
FAM={"R":["R"],"five":CAL};A=.1;OUT={};SIM={}
def rk(lo_,hi_,a=A):
    n=len(lo_);i=int(np.floor((n+1)*a/2));j=int(np.ceil((n+1)*(1-a/2)));assert i>=1 and j<=n;return np.sort(lo_)[i-1],np.sort(hi_)[j-1]
def sc(s,p,d): m,g=lo.musd(s.base,p,d);return (np.sqrt(d.ahi.values)-m)/g
def one(d,r): g=d.assign(u=r.random(len(d)));return g.loc[g.groupby("id").u.idxmin()].drop(columns="u")
NT=200;acc={};ns=[]
for k in range(5):
    s,C=setup(k);E=pd.concat([D[D.fold==k],N[N.fold==k]],ignore_index=True)
    for fam,G in FAM.items():
        p=s.ps if fam=="R" else s.ps2;c=C[C.scen.isin(G)].reset_index(drop=True);e=E[E.scen.isin(G)].reset_index(drop=True);c["r"]=sc(s,p,c);ns.append(c.id.nunique())
        base=s.two(e,A) if fam=="R" else rint(s,C,e,A)
        g=c.groupby("id").r;qm=rk(g.min().values,g.max().values)
        for nm,(l,h,m) in(("published",base),("largest score per patient",lo.interval(s.base,p,qm,e))):
            OUT.setdefault((fam,nm),[]).append(per(e,l,h,m).astype(float));SIM.setdefault((fam,nm),[]).append(pd.Series((l<=e.ahi.values)&(e.ahi.values<=h)).groupby(e.id.values).all())
        r=np.random.default_rng([31,k,len(G)])
        for t in range(NT):
            a=one(c,r) if fam=="R" else one(c,r);q=rk(a.r.values,a.r.values);x=one(e,r);l,h,m=lo.interval(s.base,p,q,x);acc.setdefault((fam,t),[]).append(per(x.assign(scen="one"),l,h,m).astype(float))
print("calibration patients per fold",sorted(set(ns)))
def line(nm,q):
    g=q.groupby(level="id").mean();a=g.ahi.values;v=lambda c,w=None:(g[c].values if w is None else g[c].values[w]);r=np.random.default_rng(7);ix=r.integers(0,len(g),(2000,len(g)));ci=np.percentile(g["cov"].values[ix].mean(1),[2.5,97.5]);P=a>=15
    print(f"{nm:55s} cov {100*g['cov'].mean():.1f} [{100*ci[0]:.1f}, {100*ci[1]:.1f}] width {g.width.mean():.1f} neg-report {100*g.miss.values[P].mean():.2f} over {100*g.fp.values[~P].mean():.2f} repeat {100*g.rep.mean():.1f}");return g
for fam in FAM:
    for nm in("published","largest score per patient"):
        q=pd.concat(OUT[fam,nm]);line(fam+" | "+nm,q);z=pd.concat(SIM[fam,nm]);print("     all patterns of a patient covered at once %.1f"%(100*z.mean()),"| by pattern",{x:round(100*q.loc[x]["cov"].mean(),1) for x in q.index.get_level_values(0).unique()})
    Q=pd.concat([pd.concat(acc[fam,t]).assign(t=t) for t in range(NT)]);line(fam+" | one pattern per patient",Q);cv=Q.groupby("t")["cov"].mean();print("     single repetitions: 2.5-97.5 %%: %.1f-%.1f"%tuple(100*np.percentile(cv,[2.5,97.5])),"SD %.2f"%(100*cv.std()))
