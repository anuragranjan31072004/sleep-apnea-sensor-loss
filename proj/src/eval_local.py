"""Local label-free calibration: how many unscored complete nights does a clinic need?"""
import sys;sys.path.insert(0,"proj/src");from final import *;import local as lo,pickle
M="gru_drop_ens"; KEY=(FULL,"W:S+E+C","W:S+A+C","W:A+E+C","R")
def af(d): d=d.copy();d["A0"]=d.e/d.s;d["AF"]=d.id.map(d[d.scen==FULL].set_index("id").A0);return d
def get(sp): d=loadn(sp);return af(d[(d.meth==M)])
T,C=get("tune"),get("calib");R=Report(M);Qs=conformal(R.aw,C[C.scen=="R"])
ps=lo.fit_loss(T,mixw(T));base=lo.fit_base(pd.concat([T,C])[lambda d:d.scen==FULL]);Q=lo.quant(base,ps,C[C.scen=="R"])
def per(Z,I):
    """per patient and scenario: error, bias, covered, width, missed, repeated"""
    l,h,m=I;a=Z.ahi.values;c=np.where(m>=15,1,np.where(h<15,0,2))
    return pd.DataFrame(dict(id=Z.id.values,scen=Z.scen.values,ahi=a,ae=abs(m-a),bias=m-a,cov=(l<=a)&(a<=h),width=h-l,miss=c==0,rep=c==2)).groupby(["scen","id"]).mean()
def summ(q,s,B=2000):
    g=q.loc[s];n=len(g);r=np.random.default_rng(7);ix=np.vstack([np.arange(n),r.integers(0,n,(B,n))]);v=g.values.astype(float);k=list(g.columns);p=v[:,0]>=15;o={}
    for c in("ae","bias","cov","width","rep"): x=v[:,k.index(c)][ix].mean(1);o[c]=(x[0],*np.percentile(x[1:],[2.5,97.5]))
    x=(v[:,k.index("miss")][ix]*p[ix]).sum(1)/p[ix].sum(1);o["miss"]=(x[0],*np.nanpercentile(x[1:],[2.5,97.5]));return o
if __name__=="__main__":
    out={}
    D=af(pd.read_parquet("proj/results/nights_device.parquet"));A,E=D[D.split=="calib"],D[D.split=="test"]
    out["dev","source"]=per(E,interval(R.aw,Qs,E));out["dev","ignore"]=per(E,interval(R.ag,conformal(R.ag,C[C.scen==FULL]),E));ids=np.array(sorted(A.id.unique()))
    for n in(5,10,25,50,100,200):
        L_=[]
        for k in range(20 if n<200 else 1):
            c=A[A.id.isin(np.random.default_rng([n,k]).choice(ids,n,False))];p=lo.fit_loss(c,mixw(c),prior=ps);L_.append(per(E,lo.interval(base,p,Q,E)))
        out["dev",n]=sum(x.astype(float) for x in L_)/len(L_); out["dev",n,"sd"]={s:np.std([x.loc[s]["cov"].mean() for x in L_]) for s in KEY}
    N=af(loadn("test")[lambda d:d.meth==M]);out["mgh","source"]=per(N,interval(R.aw,Qs,N));out["mgh","local"]=per(N,lo.interval(base,ps,Q,N))
    U=get("ucd");out["ucd","source"]=per(U,interval(R.aw,Qs,U));q=[]
    for i in U.id.unique(): c=U[U.id!=i];q.append(per(U[U.id==i],lo.interval(base,lo.fit_loss(c,mixw(c),prior=ps),Q,U[U.id==i])))
    out["ucd","local"]=pd.concat(q).sort_index()
    pickle.dump(out,open("proj/results/local.pkl","wb"))
    for k,q in out.items():
        if len(k)==3: print(k,{a:round(b,3) for a,b in q.items()});continue
        for s in KEY: o=summ(q,s);print(k,s," ".join(f"{a} {x[0]:.3f}[{x[1]:.3f},{x[2]:.3f}]" for a,x in o.items()))
