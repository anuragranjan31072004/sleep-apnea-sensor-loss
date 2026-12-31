"""Paired comparison of the rules at Athens; thresholds 5, 15, 30."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from robust import *
s,C=setup(99);U=rd("athens")
for nm in("main","wide"):
    u=U[U.id.isin(open('proj/results/v5/athens_'+dict(main='main',wide='all')[nm]+'_ids.txt').read().split())]
    for sc in(FULL,"R","W:A+E+C"):
        E=u[u.scen==sc];z={"two":s.two(E),"str":rint(s,C,E,.1)};h4=np.minimum(1-E.l0,1-E.l1)*E.trt>=4;A=E.A0.values
        for t in(5,15,30):
            r={"always":(A>=t).astype(int),"four-hour":np.where(h4,(A>=t).astype(int),2)}
            for k,(l,h,m) in z.items():r[k+" asym"]=np.where(m>=t,1,np.where(h<t,0,2));r[k+" cons"]=np.where(l>=t,1,np.where(h<t,0,2))
            G={k:pd.DataFrame(dict(id=E.id.values,p=E.ahi.values>=t,m=c==0,o=c==1,r=c==2)).astype({x:float for x in"mor"}).groupby("id").mean() for k,c in r.items()};p=(G["always"].p>0).values;n=len(p);ix=np.random.default_rng(7).integers(0,n,(2000,n));print(nm,sc,"cut",t,"n",n,"above",p.sum(),"|"," ; ".join(f"{k}: missed {100*g.m[p].mean():.1f} over {100*g.o[~p].mean() if (~p).any() else float('nan'):.1f} repeat {100*g.r.mean():.1f}" for k,g in G.items()))
            if t!=5:
                for k in("two asym","str asym"):
                    d=(G[k].m-G["four-hour"].m).values;e=(G[k].r-G["four-hour"].r).values;b=(d[ix]*p[ix]).sum(1)/p[ix].sum(1);print("    ",k,"- four-hour: missed %.1f [%.1f, %.1f]"%(100*d[p].mean(),*np.percentile(100*b,[2.5,97.5])),"repeat %.1f [%.1f, %.1f]"%(100*e.mean(),*np.percentile(100*e[ix].mean(1),[2.5,97.5])))
