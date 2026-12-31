"""Decision rules at matched safety. Each rule's level is chosen on the four source folds under random sensor failure so that a target missed rate is controlled (conformal risk control), then used unchanged on the fifth fold under every loss mechanism.
Also a cost rule on the predictive distribution, and exact counts of missed severe patients."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *
D=rd("mgh");N=pd.read_parquet("proj/results/v4/mnar.parquet");N["A0"]=N.e/N.s;N["AF"]=np.nan
KEEP=[FULL,"W:A+E+C","W:S+E+C","W:C","R","M"];AL=np.r_[.005,.01,.02,.03,.05,.07,.1,.13,.17,.2,.25,.3,.4,.5];HR=np.arange(0,9,.5)
LN=["MCAR","INT","MAR","MNAR-ev","MNAR-qu","MNAR-sev","S3-random","S3-most","S3-fewest"]
def code(m,h): return np.where(m>=15,1,np.where(h<15,0,2))
def agg(Z,c): return pd.DataFrame(dict(id=Z.id.values,scen=Z.scen.values,ahi=Z.ahi.values,miss=c==0,rep=c==2,fp=c==1)).groupby(["scen","id"]).mean()
def rules(s,E,rl):
    o={}
    if rl=="hours": v=np.minimum(1-E.l0,1-E.l1).values*E.trt.values;return {h:np.where(v>=h,(E.A0.values>=15).astype(int),2) for h in HR}
    for a in AL: l,h,m=s.two(E,a) if rl=="two-part" else s.ign(E,a);o[a]=code(m,h)
    return o
def crc(s,K,rl,t):                       # least cautious level with (n/(n+1)) R + 1/(n+1) <= t
    C=K[(K.scen=="R")&(K.ahi>=15)];r=rules(s,C,rl);n=C.id.nunique();ks=sorted(r,reverse=rl!="hours")
    for k in ks:
        if n/(n+1)*agg(C,r[k]).miss.mean()+1/(n+1)<=t:return k
    return ks[-1]
RL=("two-part","ignore","hours");O={};L=[];pd_=[]
if __name__=="__main__":
    for k in range(5):
        K=D[D.fold!=k];s=Src(K);E=pd.concat([D[(D.fold==k)&D.scen.isin(KEEP)],N[N.fold==k]],ignore_index=True)
        for rl in RL:
            for t in(.01,.02): a=crc(s,K,rl,t);L.append((rl,t,k,a));c=rules(s,E,rl)[a];O.setdefault((rl,f"target {t}"),[]).append(agg(E,c))
        for nm,c in(("two-part","90%"),("ignore","90%")): O.setdefault((nm,c),[]).append(agg(E,rules(s,E,nm)[.1]))
        O.setdefault(("hours","4 h"),[]).append(agg(E,rules(s,E,"hours")[4.]));O.setdefault(("always report","-"),[]).append(agg(E,(E.A0.values>=15).astype(int)))
        # predictive distribution for the cost rule
        r=(np.sqrt(s.C.ahi.values)-lo.musd(s.base,s.ps,s.C)[0])/lo.musd(s.base,s.ps,s.C)[1];qs=np.quantile(r,np.linspace(.0025,.9975,200));m,sg=lo.musd(s.base,s.ps,E);S15=((m[:,None]+sg[:,None]*qs)>=np.sqrt(15)).mean(1);S30=((m[:,None]+sg[:,None]*qs)>=np.sqrt(30)).mean(1);l,h,md=s.two(E,.1);pd_.append(E[["id","scen","rep","ahi","A0","l0","l1","l2","l3"]].assign(p15=S15,p30=S30,lo=l,hi=h,pt=md,ig=rules(s,E,"ignore")[.1],tp=code(md,h),hr=rules(s,E,"hours")[4.]))
    O={k:pd.concat(v).sort_index() for k,v in O.items()};PD=pd.concat(pd_,ignore_index=True);PD.to_parquet("proj/results/v4/decide_dist.parquet");pickle.dump((O,L),open("proj/results/v4/decide.pkl","wb"));L=pd.DataFrame(L,columns=["rule","target","fold","level"]);print(L.pivot_table(index=["rule","target"],columns="fold",values="level"))
    R=[]
    for (rl,v),q in O.items():
        for z in KEEP+LN:
            g=q.loc[z];r=np.random.default_rng(7);n=len(g);ix=np.vstack([np.arange(n),r.integers(0,n,(1000,n))]);a=g.ahi.values;f=lambda c,w:((g[c].values.astype(float)[ix]*w[ix]).sum(1)/w[ix].sum(1));o=dict(rule=rl,setting=v,scenario=z)
            for nm,c,w in(("missed15","miss",a>=15),("missed_severe","miss",a>=30),("repeat","rep",a>=0),("falsepos","fp",a<15)): x=100*f(c,w);o[nm]=x[0];o[nm+"_lo"],o[nm+"_hi"]=np.percentile(x[1:],[2.5,97.5])
            R.append(o)
    R=pd.DataFrame(R);R.to_csv("proj/results/v4/decision_rules.csv",index=False);print(R[["rule","setting","scenario","missed15","missed_severe","repeat","falsepos"]].round(2).pivot(index="scenario",columns=["rule","setting"],values=["missed15","repeat"]).to_string());print(R.pivot(index="scenario",columns=["rule","setting"],values="missed_severe").round(2).to_string())
    print("== paired differences against the hours rule at target 1%")
    for z in KEEP+LN:
        a,b,c=(O[x,"target 0.01"].loc[z] for x in RL);p=a.ahi.values>=15
        def d(x,y,col,w): g=(x[col].astype(float)-y[col].astype(float)).values;ix=np.random.default_rng(7).integers(0,len(g),(2000,len(g)));t=(g[ix]*w[ix]).sum(1)/w[ix].sum(1);return np.round(100*np.r_[(g*w).sum()/w.sum(),np.percentile(t,[2.5,97.5])],1)
        print(z,"vs hours: missed",d(a,c,"miss",p),"repeat",d(a,c,"rep",np.ones(len(p))),"| vs plain: missed",d(a,b,"miss",p),"repeat",d(a,b,"rep",np.ones(len(p))))
    print("== coverage and class bias under every mechanism (two-part, 90%)")
    PD["cov"]=(PD.lo<=PD.ahi)&(PD.ahi<=PD.hi);PD["w"]=PD.hi-PD.lo;PD["b"]=PD.A0-PD.ahi;PD["cl"]=np.digitize(PD.ahi,[5,15,30]);x=PD.groupby(["scen","id"]).agg(cov=("cov","mean"),w=("w","mean"),b=("b","mean"),cl=("cl","first"));T=x.groupby("scen").agg(cov=("cov","mean"),width=("w","mean"));T=T.join(x.groupby(["scen","cl"]).b.mean().unstack().add_prefix("bias"));T=T.join(x.groupby(["scen","cl"])["cov"].mean().unstack().add_prefix("cov"));T["lost_share"]=PD.groupby("scen")[["l0","l1","l2","l3"]].mean().mean(1);print(T.round(3).to_string());T.to_csv("proj/results/v4/mechanisms.csv")
    print("== cost rule (repeat = 1; false positive = 3)")
    for cm,cs in((5,10),(10,30),(20,60),(50,150)):
        d=PD;c0=cm*(d.p15-d.p30)+cs*d.p30;c1=3*(1-d.p15);ch=np.where((c0<1)&(c0<=c1),0,np.where((c1<1)&(c1<c0),1,2))
        def cost(c): return np.where(c==2,1.,np.where(c==1,3.*(d.ahi<15),np.where(d.ahi>=30,cs,np.where(d.ahi>=15,cm,0))))
        al=(d.A0>=15).astype(int).values;x=pd.DataFrame(dict(scen=d.scen,id=d.id,cost=cost(ch),two=cost(d.tp.values),ignore=cost(d.ig.values),four=cost(d.hr.values),report=cost(al),rep=(ch==2).astype(float))).groupby(["scen","id"]).mean().groupby("scen").mean();print(cm,cs,"\n",x.loc[["R","M","W:A+E+C","MNAR-ev","MNAR-sev",FULL]].round(3).to_string())
