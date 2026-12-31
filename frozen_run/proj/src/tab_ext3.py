"""Table of new sites, with the widen-only safeguard (safeguard.py)."""
import pickle
U=pickle.load(open("proj/results/eval3_sites_1-2.pkl","rb"));D=pickle.load(open("proj/results/dev3.pkl","rb"));S=pickle.load(open("proj/results/safe.pkl","rb"))
F,L,R="W:S+A+E+C","W:A+E+C","R"
def c(o,s): q=o.loc[s].astype(float);return "%.0f (%.0f)"%(100*q["cov"].mean(),q["width"].mean())
G=[("Dublin, 25 patients",dict(before=U["ucd","scored",0,.1],scored=S["ucd",.1,"scored"],both=S["ucd",.1,"both"],safe=S["ucd",.1,"safe"]))]
for n,l in(("all","All three, 200 patients"),("flow","Airflow sensor only"),("belts","Effort belts only"),("oximeter","Oximeter only")): G.append((l,dict(before=D[n,"before"],**{k:S[n,"first",k] for k in("scored","both","safe")})))
T=[r"\begin{tabular}{@{}lccccccccc@{}}\toprule",r" & \multicolumn{2}{c}{No sensor lost} & \multicolumn{4}{c}{SpO$_2$ lost all night} & \multicolumn{3}{c}{Random times}\\ \cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(l){8-10}",r"Site or change & Before & Scored & Before & Scored & + Unscored & Safeguard & Before & Scored & Safeguard\\ \midrule"]
for i,(l,g) in enumerate(G): T.append((r"\multicolumn{10}{@{}l}{\textit{Equipment changed by software}}\\"+"\n" if i==1 else "")+l+" & "+" & ".join([c(g[k],F) for k in("before","scored")]+[c(g[k],L) for k in("before","scored","both","safe")]+[c(g[k],R) for k in("before","scored","safe")])+r"\\")
T.append(r"\bottomrule\end{tabular}");open("proj/paper/tab_ext.tex","w").write("\n".join(T));print("\n".join(T))
