import sys;sys.path.insert(0,"proj/src");from final import *;import pickle,json
r=pickle.load(open("proj/results/final.pkl","rb"));t=r["test"];u=r["ucd"]; M="gru_drop_ens"
f2=lambda x:f"{x[0]:.2f}"; ciw=lambda x,k=1,m=1:f"{x[0]*m:.{k}f} [{x[1]*m:.{k}f}, {x[2]*m:.{k}f}]"
cols=[FULL,"W:S+E+C","W:S+A+C","W:S+A+E","W:A+E+C","R"]
def row(l,m,b=False):
    c=[]
    for s in cols:
        if (m,s) in t["mae"]: v=f"{t['mae'][m,s][0]:.2f}"
        elif m=="ded" and s==FULL: v=f"{t['mae']['full',s][0]:.2f}"
        else: v="--"
        c.append(r"\textbf{%s}"%v if b else v)
    return l+" & "+" & ".join(c)+r" \\"
p=t["point"]
T=[r"\begin{tabular}{@{}lcccccc@{}}",r"\toprule",r" & None & \multicolumn{4}{c}{Lost for the whole night} & Random\\ \cmidrule(lr){3-6}",r"Method & lost & Flow & Effort & Heart & SpO$_2$ & times\\ \midrule",
 row("Trees, full-sensor, median fill","impute"),row("Trees, full-sensor, left blank","full"),row("Trees, one model per subset (15)","ded"),row("Trees, one loss-trained model","drop"),row("Network, full-sensor","gru_full_1"),row("Network, loss-trained (used)",M,True),row("Scoring only the all-sensor part","validonly"),r"\midrule",
 r"Used: $R^2$ & "+" & ".join(f"{p.loc[(M,s),'R2']:.2f}" for s in cols)+r" \\",r"Used: 4-class accuracy (\%) & "+" & ".join(f"{100*p.loc[(M,s),'acc4']:.1f}" for s in cols)+r" \\",r"Used: weighted $\kappa$ & "+" & ".join(f"{p.loc[(M,s),'kappa']:.2f}" for s in cols)+r" \\",r"Used: sensitivity at 15 (\%) & "+" & ".join(f"{100*p.loc[(M,s),'sens15']:.1f}" for s in cols)+r" \\",r"Used: specificity at 15 (\%) & "+" & ".join(f"{100*p.loc[(M,s),'spec15']:.1f}" for s in cols)+r" \\",r"Used: event detection, AUC & "+" & ".join((f"{t['epoch'][s][0]:.3f}" if s in t['epoch'] else "--") for s in cols)+r" \\",r"\bottomrule\end{tabular}"]
open("proj/paper/tab_point.tex","w").write("\n".join(T))
iv=t["iv"].set_index(["scen","k"]); de=t["dec"].set_index(["scen","rule"])
def irow(l,k,b): return l+" & "+" & ".join(f"{100*iv.loc[(s,k),'cov'][0]:.1f} ({iv.loc[(s,k),'width'][0]:.1f})" for s in(FULL,"W:A+E+C","P:S:0.5","R"))+r" \\"
def drow(l,k): return l+" & "+" & ".join(f"{100*de.loc[(s,k),'missed'][0]:.1f} / {100*de.loc[(s,k),'repeat'][0]:.1f}" for s in(FULL,"W:A+E+C","P:S:0.5","R"))+r" \\"
T=[r"\begin{tabular}{@{}lcccc@{}}",r"\toprule",r" & None & SpO$_2$ lost & SpO$_2$ lost & Random\\",r" & lost & all night & at mid-night & times\\ \midrule",r"\multicolumn{5}{@{}l}{\textit{Coverage, \% (mean width, events/h); target 90\%}}\\",irow("Ignores the loss","ag",0),irow("Treat as lost all night","mm",0),irow("Loss-aware (proposed)","aw",1),r"\midrule",r"\multicolumn{5}{@{}l}{\textit{Missed, \% / repeat tests, \%}}\\",drow("Always report","point"),drow("4-hour rule \\cite{kapur17}","4h"),drow("Ignores the loss","ag"),drow("Treat as lost all night","mm"),drow("Loss-aware (proposed)","aw"),r"\bottomrule\end{tabular}"]
open("proj/paper/tab_dec.tex","w").write("\n".join(T)); print(open("proj/paper/tab_point.tex").read()); print(open("proj/paper/tab_dec.tex").read())
w=t["iv"][t["iv"].scen.str.startswith("W")]
for k in("ag","aw","mm"): c=[x[0] for x in w[w.k==k]["cov"]]; print(k,"cov range over 15",min(c),max(c))
print("falsepos R",de.loc[("R","aw"),"fp"],de.loc[("R","point"),"fp"]); print("within1",p.loc[(M,FULL),"within1"],p.loc[(M,"W:A+E+C"),"within1"])
print({s:t["epoch"][s] for s in t["epoch"]}); print("ucd",{s:(u["point"].loc[(M,s),["MAE","bias","R2","acc4","under"]].round(3).tolist()) for s in cols})
print("sev cov aware R",[round(t["iv"].set_index(["scen","k"]).loc[("R","aw"),f"c{j}"],3) for j in range(4)])
# cohort table and second-hospital table
S=json.load(open("proj/results/split.json"))["split"]; C=[]
age={"train":"54.9 (14.7)","tune":"54.0 (15.3)","calib":"55.5 (13.4)","test":"55.3 (13.7)"}; male={"train":67.9,"tune":62.8,"calib":67.5,"test":66.5}   # printed by posthoc_ucd.py
for k,l in(("train","Training"),("tune","Tuning"),("calib","Calibration"),("test","Test")):
    h=np.array([float(np.load(p)["ahi"]) for p in S[k]]); c=np.bincount(np.digitize(h,[5,15,30]),minlength=4); q=np.percentile(h,[50,25,75])
    C.append(f"{l} & {len(h)} & {age[k]} & {male[k]} & {q[0]:.1f} ({q[1]:.1f}--{q[2]:.1f}) & {c[0]}/{c[1]}/{c[2]}/{c[3]} \\\\")
open("proj/paper/tab_coh.tex","w").write("\n".join([r"\begin{tabular}{@{}lccccc@{}}",r"\toprule",r" & & Age, y & Male & AHI, median & Severity\\",r"Set & $n$ & mean (SD) & (\%) & (quartiles) & N/Mi/Mo/S\\ \midrule"]+C+[r"\bottomrule",r"\multicolumn{6}{@{}l}{N normal, Mi mild, Mo moderate, S severe.}\end{tabular}"]))
up=u["point"]; ui=u["iv"].set_index(["scen","k"]); ud=u["dec"].set_index(["scen","rule"]); ss=(FULL,"W:A+E+C","R")
g=lambda l,f:l+" & "+" & ".join(f(s) for s in ss)+r" \\"
post={FULL:(92.0,22.1,7.7,24.0),"R":(95.8,29.0,4.2,34.8),"W:A+E+C":(92.0,35.0,0.0,72.0)}   # printed by posthoc_ucd.py
E_=[g("Mean absolute error, events/h",lambda s:f"{up.loc[(M,s),'MAE']:.2f}"),g("$R^2$",lambda s:f"{up.loc[(M,s),'R2']:.2f}"),g("Bias, events/h",lambda s:f"{up.loc[(M,s),'bias']:+.1f}".replace("-","$-$").replace("+","$+$")),g(r"4-class accuracy, \%",lambda s:f"{100*up.loc[(M,s),'acc4']:.1f}"),
 g(r"Coverage, \% (width)",lambda s:f"{100*ui.loc[(s,'aw'),'cov'][0]:.1f} ({ui.loc[(s,'aw'),'width'][0]:.1f})"),g(r"Missed / repeat, \%",lambda s:f"{100*ud.loc[(s,'aw'),'missed'][0]:.1f} / {100*ud.loc[(s,'aw'),'repeat'][0]:.1f}"),g(r"Missed / repeat, 4-hour rule",lambda s:f"{100*ud.loc[(s,'4h'),'missed'][0]:.1f} / {100*ud.loc[(s,'4h'),'repeat'][0]:.1f}"),
 r"\midrule\multicolumn{4}{@{}l}{\textit{After local recalibration (post hoc)}}\\",g(r"Coverage, \% (width)",lambda s:f"{post[s][0]:.1f} ({post[s][1]:.1f})"),g(r"Missed / repeat, \%",lambda s:f"{post[s][2]:.1f} / {post[s][3]:.1f}")]
open("proj/paper/tab_ext.tex","w").write("\n".join([r"\begin{tabular}{@{}lccc@{}}",r"\toprule",r" & None & SpO$_2$ lost & Random\\",r" & lost & all night & times\\ \midrule"]+E_+[r"\bottomrule\end{tabular}"]))
print(open("proj/paper/tab_coh.tex").read(),open("proj/paper/tab_ext.tex").read())
