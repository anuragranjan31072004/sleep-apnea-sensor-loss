"""Tables VII and VIII of the 8-page conference paper, from stored results."""
import pandas as pd,re
V="proj/results/v4/";R=pd.read_csv(V+"robust.csv").set_index(["method","scenario"]);D=pd.read_csv(V+"decision_rules.csv");F=pd.read_csv(V+"faults.csv").set_index(["fault","mode","interval"]);X=open("logs/a/robext.txt").read()
h=D[D.rule.str.contains("hour")&~D.setting.astype(str).str.contains("target")].set_index("scenario")
T=" & \\multicolumn{2}{c}{Coverage (\\%)} & \\multicolumn{3}{c}{Incorrect negative / repeated (\\%)}\\\\\\cmidrule(lr){2-3}\\cmidrule(l){4-6}\nPattern & Two-part & Stricter & 4-hour & Two-part & Stricter\\\\\\midrule\n"
for n,s in(("Random times","R"),("Real dropout","M"),("Many short gaps","INT"),("3 h, random","MCAR"),("3 h, most movement","MAR"),("3 h, most events","MNAR-ev"),("SpO$_2$ 3 h, most events","S3-most"),("More often if severe","MNAR-sev"),("SpO$_2$ lost all night","W:A+E+C")):
    a,b=R.loc[("two-part",s)],R.loc[("robust",s)];q=h.loc[s];m=lambda z:f"{100*z.miss:.1f} / {100*z.rep:.0f}"
    T+=f"{n} & {100*a['cov']:.0f} & {100*b['cov']:.0f} & {q.missed15:.1f} / {q["repeat"]:.0f} & {m(a)} & {m(b)}\\\\\n"
open("proj/paper/tab_kind.tex","w").write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"+T+"\\bottomrule\n\\end{tabular}\n");print(T)
T=" & \\multicolumn{2}{c}{Error (events/h)} & \\multicolumn{3}{c}{Coverage of 90\\% interval (\\%)}\\\\\\cmidrule(lr){2-3}\\cmidrule(l){4-6}\nFault & Recorded & Checked & Recorded & Checked & + stricter\\\\\\midrule\n"
for n,f in(("Oximeter stuck","oximeter stuck"),("Oximeter motion artefact","oximeter motion artefact"),("Oximeter slow averaging","oximeter slow averaging"),("ECG contact noise","ECG contact noise"),("Belts loose","belts loose"),("Airflow flat","airflow flat"),("Airflow displaced","airflow cannula displaced"),("Airflow saturated","airflow saturated"),("No fault","none")):
    a,b=F.loc[(f,"as is","two-part")],F.loc[(f,"detector","two-part")];c=float(re.search(r"robust "+re.escape(f)+r" \| detector cov ([\d.]+)",X)[1])
    T+=f"{n} & {a.MAE:.2f} & {b.MAE:.2f} & {100*a['cov']:.1f} & {100*b['cov']:.1f} & {c:.1f}\\\\\n"
open("proj/paper/tab_fault.tex","w").write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"+T+"\\bottomrule\n\\end{tabular}\n");print(T)
