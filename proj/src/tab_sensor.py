"""Table: value of each sensor (exact Shapley shares and effect of losing it all night)."""
import sys;sys.path.insert(0,"proj/src");sys.argv=["x","1-2"];from eval3 import *
S=pickle.load(open("proj/results/shapley.pkl","rb"));B=pickle.load(open("proj/results/fig3data.pkl","rb"))["B"];P=pickle.load(open("proj/results/eval3_mgh_1-2.pkl","rb"))["pt"];cl=lambda x:np.digitize(x,[5,15,30]);V,A=S["share of AHI variance explained"],S["4-class accuracy"]
T=[r"\begin{tabular}{@{}lccccc@{}}\toprule",r" & \multicolumn{2}{c}{Shapley value} & \multicolumn{3}{c}{If lost all night}\\ \cmidrule(lr){2-3}\cmidrule(l){4-6}",r"Sensor & Variance & Accuracy & MAE & Acc. & Severe\\",r" & share & (points) & & (\%) & bias\\ \midrule"]
for n,l,s in(("SpO2","SpO$_2$","W:A+E+C"),("Effort","Effort","W:S+A+C"),("Airflow","Airflow","W:S+E+C"),("Heart","Heart (ECG)","W:S+A+E"),(None,"None lost","W:S+A+E+C")):
    z=P[P.scen==s];b=B[s,3];T.append(f"{l} & "+(f"{V[n][0]:.2f} [{V[n][1]:.2f}, {V[n][2]:.2f}] & {100*A[n][0]:.1f}" if n else "-- & --")+f" & {abs(z.A0-z.ahi).mean():.2f} & {100*(cl(z.A0)==cl(z.ahi)).mean():.1f} & "+f"{b[0]:.1f} [{b[1]:.1f}, {b[2]:.1f}]".replace("-",r"$-$")+r"\\")
T.append(r"\bottomrule\end{tabular}");open("proj/paper/tab_sen.tex","w").write("\n".join(T));print("\n".join(T))
