"""Athens main cohort, two networks of each fold kept separate. usage: ath_fold.py PART(0/1)"""
import sys;w=int(sys.argv[1]);sys.argv=["x"];sys.path.insert(0,"proj/src");from cvpred import *
torch.set_num_threads(1);I=set(open("proj/results/v5/athens_main_ids.txt").read().split());NN=[nets([k],[1,2]) for k in range(5)];R=[];t=time.time()
P=[p for p in sorted(glob.glob("proj/feat/athens/*.npz"))]
for i,p in enumerate(P[w::2]):
    l=night(p,mu,sd)
    if l[6] not in I:continue
    SC=[x for x in scen(len(l[0]),l[6],10) if x[0] in("W:S+A+E+C","W:A+E+C","R")]
    for k in range(5):R+=rows(l,SC,NN[k],fold=k)
    if i%20==0:print(i,round(time.time()-t),flush=True)
pd.DataFrame(R).to_parquet(f"proj/results/athfold_{w}.parquet");print("done")
