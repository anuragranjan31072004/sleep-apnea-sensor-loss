"""What more patients bring, and what training with sensor loss brings. usage: learncurve.py FOLD ; learncurve.py eval"""
import sys;sys.path.insert(0,"proj/src");from cv import *
EP={97:48,195:36,390:24};FO=(0,1)
if __name__=="__main__" and sys.argv[1]!="eval":
    torch.set_num_threads(1);k=int(sys.argv[1]);ps,f=folds();TR=[p for p,g in zip(ps,f) if g!=k];o=np.random.default_rng(100+k).permutation(len(TR))   # nested random subsets
    for n in ([] if len(sys.argv)>2 else EP): train(f"lc{n}_{k}",100+k,[TR[i] for i in o[:n]],[],**{**KW,"E":EP[n]})
    train(f"noloss_{k}",100+k,[TR[i] for i in o[:390]],[],**{**KW,"full":1.})   # same 390 patients, no sensor loss in training
elif __name__=="__main__":
    from cvpred import *;torch.set_num_threads(1);ps,f=folds();R=[]
    T={"97":"lc97_%d","195":"lc195_%d","390":"lc390_%d","779":"cv%d_1","390, no loss in training":"noloss_%d"}
    for k in FO:
        N=[]
        for v in T.values(): n=Net2();n.load_state_dict(torch.load(f"proj/models/{v%k}.pt"));n.eval();N.append(n)
        for p,g in zip(ps,f):
            if g!=k:continue
            l=night(p,mu,sd);n=len(l[0]);SC=[("W:S+A+E+C",whole(n,(1,1,1,1)),0),("W:A+E+C",whole(n,(0,1,1,1)),0)]+[s for s in scen(n,l[6],5) if s[0]=="R"];q=sums(l,SC,N)
            for j,t in enumerate(T): R+=[dict(id=l[6],ahi=l[5],fold=k,meth=t,scen=s,rep=r,A0=float(a/b)) for (s,_,r),(a,b) in zip(SC,q[j])]
    pd.DataFrame(R).to_parquet("proj/results/learncurve.parquet");print("done")
