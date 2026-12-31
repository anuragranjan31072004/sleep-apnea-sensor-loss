"""All numbers in the paper. Run once on the locked test patients, then on the external hospital."""
import sys,pickle;sys.path.insert(0,"proj/src");from final import *; from sklearn.metrics import roc_auc_score,average_precision_score
M="gru_drop_ens"; SH={FULL:"none","W:S+E+C":"airflow","W:S+A+C":"effort","W:S+A+E":"cardiac","W:A+E+C":"SpO2","W:E+C":"SpO2+airflow","R":"random"}
res={}
for sp in("test","ucd"):
    o=run(sp); Z=o["Z"]; ids=o["ids"]; ix={k:i for i,k in enumerate(ids)}; r=res[sp]={}; E=loadn(sp); r["n"]=len(ids); a=E.drop_duplicates("id").ahi.values; r["sev"]=np.bincount(np.digitize(a,[5,15,30]),minlength=4).tolist(); r["point"]=o["point"].set_index(["meth","scen"]).round(5)
    B=2000; rg=np.random.default_rng(7); WB=np.stack([np.bincount(rg.integers(0,len(ids),len(ids)),minlength=len(ids)) for _ in range(B)])
    def per(d,v): # patient mean of v in fixed patient order
        return pd.Series(v,index=d.id.values).groupby(level=0).mean().reindex(ids).values
    def bmean(x):
        k=~np.isnan(x); return [float(x[k].mean()),*ci((WB[:,k]*x[k]).sum(1)/np.maximum(WB[:,k].sum(1),1))]
    # MAE with CI and paired differences vs every other handling
    mae={}
    for (m,s),g in E[E.scen.isin(SH)].groupby(["meth","scen"]): mae[m,s]=per(g,(g.A0-g.ahi).abs().values)
    r["mae"]={k:bmean(v) for k,v in mae.items()}; r["dmae"]={k:bmean(v-mae[M,k[1]]) for k,v in mae.items() if k[0]!=M}
    # shrinkage: slope and R2 with CI, bias by severity
    A=pd.Series(a,index=E.drop_duplicates("id").id).reindex(ids).values; sv=np.digitize(A,[5,15,30]); sh=[]
    for m in(M,"drop","ded"):
        for s,g in E[(E.meth==m)&E.scen.str.startswith("W")].groupby("scen"):
            h=per(g,g.A0.values); W=WB/WB.sum(1,keepdims=True); ma,mh=W@A,W@h; ca=W@(A*h)-ma*mh; va=W@(A*A)-ma**2; vh=W@(h*h)-mh**2
            b=np.polyfit(A,h,1)[0]; R2=np.corrcoef(A,h)[0,1]**2; q=dict(meth=m,scen=s,slope=b,slope_ci=ci(ca/va),R2=R2,R2_ci=ci(ca**2/va/vh),dci=ci(ca/va-ca**2/va/vh))
            for k in range(4):
                e=np.where(sv==k,h-A,np.nan); q[f"b{k}"]=bmean(e)
            sh.append(q)
    r["shrink"]=pd.DataFrame(sh)
    # intervals
    iv=[]
    for s,g in Z.groupby("scen"):
        for k in("ag","mm","aw"):
            c=((g["lo_"+k]<=g.ahi)&(g.ahi<=g["hi_"+k])).astype(float).values; w=(g["hi_"+k]-g["lo_"+k]).values; pc=per(g,c)
            q=dict(scen=s,k=k,cov=bmean(pc),width=bmean(per(g,w)))
            for j in range(4): q[f"c{j}"]=float(np.nanmean(np.where(sv==j,pc,np.nan)))
            iv.append(q)
    r["iv"]=pd.DataFrame(iv)
    # decisions
    dd=[]; keep={}
    for s in list(SH)+["P:S:0.25","P:S:0.5","P:A:0.5"]:
        z=Z[Z.scen==s]
        for rule in("point","4h","ag","mm","aw"):
            c=decide(z,None,rule); pos=A>=15; m0=per(z,(c==0).astype(float)); rep=per(z,(c==2).astype(float)); p1=per(z,(c==1).astype(float))
            keep[s,rule]=(np.where(pos,m0,np.nan),rep); dd.append(dict(scen=s,rule=rule,missed=bmean(np.where(pos,m0,np.nan)),repeat=bmean(rep),fp=bmean(np.where(~pos,p1,np.nan))))
        for rule in("point","4h","ag","mm"): dd.append(dict(scen=s,rule=f"aw-{rule}",missed=bmean(keep[s,"aw"][0]-keep[s,rule][0]),repeat=bmean(keep[s,"aw"][1]-keep[s,rule][1])))
    r["dec"]=pd.DataFrame(dd)
    # missed / repeat trade-off on random loss
    cv=[]
    for al in(.02,.05,.1,.15,.2,.3,.4,.5,.6,.7,.8):
        zz=o["R"].apply(Z[Z.scen=="R"][[c for c in Z.columns if not c.startswith(("lo_","hi_","pt","cm"))]],al)
        for k in("ag","mm","aw"): cv.append(dict(alpha=al,k=k,**dstat(zz,decide(zz,None,k))))
    r["curve"]=pd.DataFrame(cv)
    # epoch level
    P=[e for e in pickle.load(open("proj/results/epochs_gru_test_ucd.pkl","rb")) if e["split"]==sp]; y=np.concatenate([e["y"] for e in P])>0
    r["epoch"]={s:(roc_auc_score(y,q:=np.concatenate([e["e_"+s[2:]] for e in P])),average_precision_score(y,q)) for s in SH if s!="R"}; r["prev"]=float(y.mean()); r["Z"]=Z
pickle.dump(res,open("proj/results/final.pkl","wb"))
pd.set_option("display.width",250)
f=lambda x:"%.3f [%.3f, %.3f]"%tuple(x)
for sp,r in res.items():
    print("=====",sp,r["n"],r["sev"],"prev",r["prev"]); p=r["point"].reset_index(); print(p[p.scen.isin(SH)][["meth","scen","MAE","bias","R2","slope","acc4","within1","kappa","sens15","spec15"]].round(3).to_string())
    for k,v in r["mae"].items(): print("MAE",k,f(v)," diff to ours",f(r["dmae"][k]) if k in r["dmae"] else "")
    q=r["shrink"]; q=q[q.meth==M]; print("\n".join(f"{t.scen} slope {t.slope:.3f} {np.round(t.slope_ci,3)} R2 {t.R2:.3f} {np.round(t.R2_ci,3)} d {np.round(t.dci,3)} b0 {f(t.b0)} b1 {f(t.b1)} b2 {f(t.b2)} b3 {f(t.b3)}" for t in q.itertuples()))
    print("\n".join(f"{t.scen:12s} {t.k} cov {f(t.cov)} w {f(t.width)} by sev {np.round([t.c0,t.c1,t.c2,t.c3],2)}" for t in r["iv"].itertuples() if t.scen in SH or t.scen.startswith("P:S")))
    print("\n".join(f"{t.scen:12s} {t.rule:9s} missed {f(t.missed)} repeat {f(t.repeat)} fp {f(t.fp) if isinstance(t.fp,list) else ''}" for t in r["dec"].itertuples())); print(r["epoch"])
