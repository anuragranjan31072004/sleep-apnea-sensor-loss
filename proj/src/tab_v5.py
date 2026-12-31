"""Tables of the revised paper from the v5 results."""
import pandas as pd,numpy as np
V="proj/results/v5/";P="proj/paper/"
U=pd.read_csv("proj/results/v4/uncertainty_methods.csv");U=U[U.level.round(2)==.9].set_index(["method","scenario"]);R=pd.read_csv("proj/results/v4/robust.csv").set_index(["method","scenario"]);A=pd.read_csv(V+"ath_main.csv");A0=A[A.k==0].set_index(["method","loss"]);F="W:S+A+E+C";S="W:A+E+C"
c=lambda x:f"{100*x:.0f}"
def row(n,b,a,src=U):
    f=lambda s:f"{c(src.loc[(b,s),'cov'])} ({src.loc[(b,s),'width']:.0f})" if b else "--";x=src.loc[(b,"R")] if b else None;cl=[c(x[k]) for k in(["cov_class0","cov_class1","cov_class2","cov_class3"] if src is U else ["cov0","cov1","cov2","cov3"])] if b else ["--"]*4;g=lambda s:f"{c(A0.loc[(a,s),'cov'])} ({A0.loc[(a,s),'width']:.0f})" if a else "--"
    return " & ".join([n,f(F),f(S),f("R"),*cl,g(F),g(S),g("R")])+"\\\\\n"
t="\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Boston, 974 patients} & \\multicolumn{4}{c}{By AHI, random times} & \\multicolumn{3}{c}{Athens, 215 patients, no local data}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\\cmidrule(l){9-11}\nMethod & None lost & SpO$_2$ lost & Random & 0--5 & 5--15 & 15--30 & 30+ & None lost & SpO$_2$ lost & Random\\\\\\midrule\n"
for r in(("Ignores the loss","ignore","plain"),("Mask-conditional","treat as lost","mask-conditional"),("One-stage fit","one-stage","one-stage"),("Quantile regression, conformal","quantile boosting","quantile regression"),("Two-part","two-part","two-part"),("Two-part, weighted for the new site",None,"weighted")):t+=row(*r)
t+=row("Two-part, stricter level","robust","stricter level",R);open(P+"tab_meth.tex","w").write(t+"\\bottomrule\n\\end{tabular}\n");print(t)
Q=pd.read_csv(V+"rules.csv");Q=Q[Q.loss=="random"].set_index(["cut","rule"]);nm=[("Always report","always report","always report"),("Four-hour comparator \\cite{kapur17}","four-hour rule","four-hour"),("Ignores the loss, asymmetric","plain interval, asymmetric","plain"),("Two-part, asymmetric","two-part, asymmetric","two-part"),("Two-part, conservative","two-part, conservative","two-part, conservative"),("Stricter, asymmetric","stricter, asymmetric","stricter level"),("Stricter, conservative","stricter, conservative","stricter level, conservative"),("Probability 0.9 either way","probability 0.9",None)]
t="\\begin{tabular}{@{}lccccccccccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Cut-off 5} & \\multicolumn{5}{c}{Cut-off 15} & \\multicolumn{3}{c}{Cut-off 30} & \\multicolumn{3}{c}{Athens, cut-off 15}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-9}\\cmidrule(lr){10-12}\\cmidrule(l){13-15}\nRule & Inc. & Over & Repeat & Inc. & Over & Repeat & Sens. & Spec. & Inc. & Over & Repeat & Inc. & Over & Repeat\\\\\n & neg. & & & neg. & & & & & neg. & & & neg. & &\\\\\\midrule\n".replace("lccccccccccccccc","lcccccccccccccc")
for n,b,a in nm:
    f=lambda k,*z:[f"{Q.loc[(k,b),x]:.1f}" for x in z];y=A0.loc[(a,F)] if a else None
    t+=" & ".join([n,*f(5,"under","over","repeat"),*f(15,"under","over","repeat","sens","spec"),*f(30,"under","over","repeat"),*([f"{100*y[x]:.1f}" for x in("miss","fp","rep")] if a else ["--"]*3)])+"\\\\\n"
open(P+"tab_rules.tex","w").write(t+"\\bottomrule\n\\end{tabular}\n");print(t)
K=pd.read_csv(V+"cost.csv");K=K[(K.loss=="random")&(K.prevalence=="study")].set_index("rule")
t="\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Per 1000 tests} & \\multicolumn{2}{c}{Cost at}\\\\\\cmidrule(lr){2-4}\\cmidrule(l){5-6}\nRule & Repeated & Inc. neg. & Overcalled & 3 & 10\\\\\\midrule\n"
for n,b,_ in nm:
    x=K.loc[b];t+=f"{n.replace(' \\cite{kapur17}','')} & {x.rep_ if hasattr(x,'rep_') else x['rep']:.0f} & {x['miss']:.0f} & {x['over']:.0f} & {x['cost_10_3']:.2f} & {x['cost_10_10']:.2f}\\\\\n"
open(P+"tab_cost.tex","w").write(t+"\\bottomrule\n\\end{tabular}\n");print(t)
G=pd.read_csv(V+"subgroups.csv");G=G[G.loss=="R"].set_index("group");t="\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nGroup & Patients & Coverage & Inc. neg. & Over & Repeat\\\\\\midrule\n"
for n,k in(("All","all"),("Men","men"),("Women","women"),("Under 45 years","age <45"),("45 to 64 years","age 45-64"),("65 years or over","age >=65"),("AHI below 5","sev 0"),("AHI 5 to 15","sev 1"),("AHI 15 to 30","sev 2"),("AHI 30 or more","sev 3")):
    x=G.loc[k];e=lambda v:"--" if str(v)=="-" else str(v).split(" ")[0];t+=f"{n} & {x.n if not callable(x.n) else x['n']} & {e(x['cover'])} & {e(x['under'])} & {e(x['over'])} & {e(x['repeat'])}\\\\\n"
open(P+"tab_sub.tex","w").write(t+"\\bottomrule\n\\end{tabular}\n");print(t)
t="\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & None lost & SpO$_2$ lost & Random\\\\\n";Z=[F,S,"R"]
def L(n,f):return n+" & "+" & ".join(f(s) for s in Z)+"\\\\\n"
for ti,B in(("Frozen networks, untouched test",A),("Corrected networks, second run",pd.read_csv(V+"ath_corr.csv"))):
    g=lambda m,k,s:B[(B.method==m)&(B.k==k)&(B.loss==s)].iloc[0]
    t+="\\midrule\n\\multicolumn{4}{@{}l}{\\textit{"+ti+"}}\\\\\n"+L("Mean absolute error",lambda s:f"{g('always report',0,s)['ae']:.1f}")
    for n,m,k in(("Two-part, 0 nights","two-part",0),("Stricter, 0 nights","stricter level",0),("Two-part, 10 nights","two-part",10),("Stricter, 10 nights","stricter level",10),("Stricter, 25 nights","stricter level",25)):t+=L(n,lambda s:f"{100*g(m,k,s)['cov']:.0f} ({g(m,k,s)['width']:.0f})")
    for n,m,k in(("Four-hour comparator$^*$","four-hour",0),("Two-part, 0 nights$^*$","two-part",0),("Stricter, 0 nights$^*$","stricter level",0),("Stricter, 10 nights$^*$","stricter level",10)):t+=L(n,lambda s:f"{100*g(m,k,s)['miss']:.1f} / {100*g(m,k,s)['rep']:.1f}")
open(P+"tab_ath.tex","w").write(t+"\\bottomrule\n\\multicolumn{4}{@{}l}{Coverage of the 90\\% interval in \\% (mean width in events/h).}\\\\\n\\multicolumn{4}{@{}l}{$^*$Incorrect negative report rate / repeat rate in \\%, cut-off 15.}\n\\end{tabular}\n");print(t)
S2=pd.read_csv(V+"subgroups2.csv");S2=S2[S2.loss=="R"].set_index("group");t=open(P+"tab_sub.tex").read().replace("\\bottomrule\n","\\midrule\n");e=lambda v:"--" if str(v) in("-","nan") else str(v).split(" ")[0]
for n,k in(("Women, 65 or over","Women 65+"),("Men, 65 or over","Men 65+"),("Sleep efficiency below 70\\%","Sleep efficiency below 70%"),("SpO$_2$ $<$90\\% for $>$10\\% of sleep","SpO2 below 90% for over 10% of sleep"),("SpO$_2$ $<$90\\% for $\\le$1\\% of sleep","SpO2 below 90% for up to 1%"),("Mostly central or mixed*","Half or more of events central or mixed (AHI>=5)"),("REM AHI twice NREM*","REM AHI at least twice NREM (AHI>=5)")):
    x=S2.loc[k];t=t.replace("\\bottomrule\n","");
    if "\\end{tabular}" in t:t=t.replace("\\end{tabular}\n","")
    t+=f"{n} & {x['n']} & {e(x['cover'])} & {e(x['under'])} & {e(x['over'])} & {e(x['rep'])}\\\\\n"
open(P+"tab_sub.tex","w").write(t+"\\bottomrule\n\\end{tabular}\n");print(t)
