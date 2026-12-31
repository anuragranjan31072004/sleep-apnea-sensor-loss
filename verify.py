"""Compares the results made by run_analyses.sh with the values used in the paper (folder expected)."""
import pandas as pd,numpy as np,sys
P=[("robust.csv","proj/results/v4/robust.csv"),("rules.csv","proj/results/v5/rules.csv"),("cost.csv","proj/results/v5/cost.csv"),("uncertainty_methods.csv","proj/results/v4/uncertainty_methods.csv"),("theory_subsets.csv","proj/results/v4/theory_subsets.csv"),("faults.csv","proj/results/v4/faults.csv"),("paired_tests.csv","proj/results/v4/paired_tests.csv"),("athens_corrected.csv","proj/results/v5/shift_athens_athens_main_ids.csv"),("athens_frozen.csv","frozen_run/proj/results/v5/shift_athens_athens_main_ids.csv")]
bad=0
for a,b in P:
    x,y=pd.read_csv("expected/"+a),pd.read_csv(b);c=x.select_dtypes("number").columns;ok=x.shape==y.shape and np.allclose(x[c],y[c],atol=1e-6,equal_nan=True);bad+=not ok;print("same     " if ok else "DIFFERENT",a)
for a in("patient_cal.txt","ath_match.txt"):
    ok=open("expected/"+a).read()==open("logs/"+a).read();bad+=not ok;print("same     " if ok else "DIFFERENT",a)
sys.exit(bad>0)
