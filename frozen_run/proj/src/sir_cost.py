"""Repeat burden per 1000 tests and cost in units of one repeat test (no currency: prices differ between countries). Cut-off 15."""
import sys;sys.path.insert(0,"proj/src");from sir_rules import *
W=["always report","four-hour rule","plain interval, asymmetric","two-part, asymmetric","two-part, conservative","stricter, asymmetric","stricter, conservative","probability 0.9"]
def comp(sc,prev=None):
    z=Z[Z.scen==sc];o={}
    for n,c in rules(z,15).items():
        g=pd.DataFrame(dict(id=z.id.values,a=z.ahi.values,m=c==0,r=c==2,h=c==1)).groupby("id").mean();o[n]=g
    return o
def per1000(g,prev=None):
    p=g.a>=15;pv=p.mean() if prev is None else prev;w=np.where(p,pv/p.sum(),(1-pv)/(~p).sum());return dict(rep=1000*(w*g.r).sum(),miss=1000*(w*g.m*p).sum(),miss_sev=1000*(w*g.m*(g.a>=30)).sum(),over=1000*(w*g.h*~p).sum())
R=[]
for sc,nm in(("R","random"),("M","real"),("MNAR-ev","3h most events"),("W:S+A+E+C","none")):
    G=comp(sc)
    for pv in(None,.3):
        base=None
        for n in W:
            d=per1000(G[n],pv);R.append(dict(loss=nm,prevalence="study" if pv is None else pv,rule=n,**d,**{f"cost_{cm}_{co}":(d["rep"]+cm*d["miss"]+2*cm*d["miss_sev"]+co*d["over"])/1000 for cm in(5,10,20,50) for co in(1,3,6,10)}))
R=pd.DataFrame(R);R.to_csv("proj/results/v5/cost.csv",index=False)
for l in("random","real"):
    for pv in("study",.3):print(l,pv);print(R[(R.loss==l)&(R.prevalence==pv)][["rule","rep","miss","miss_sev","over","cost_10_1","cost_10_3","cost_10_6","cost_10_10"]].round(3).to_string(index=False))
q=R[(R.prevalence=="study")]
for l in("random","real","3h most events","none"):
    x=q[q.loss==l].set_index("rule");c=x.filter(like="cost_");print(l,"cheapest rule by (missed cost, overcall cost):",{k[5:]:c[k].idxmin() for k in c})
x=q[q.loss=="random"].set_index("rule");a,b=x.loc["two-part, asymmetric"],x.loc["two-part, conservative"];print("break-even overcall cost, conservative against asymmetric:",(b.rep-a.rep)/(a.over-b.over));a,b=x.loc["two-part, asymmetric"],x.loc["stricter, asymmetric"];print("extra repeats per missed patient avoided, stricter vs two-part",(b.rep-a.rep)/(a.miss-b.miss));a=x.loc["always report"];b=x.loc["two-part, asymmetric"];print("always->two-part repeats per missed avoided",(b.rep-a.rep)/(a.miss-b.miss))
