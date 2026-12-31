"""Audit: features are made with whole-night filters, so a masked sensor could leak its later part into its earlier part. Here the raw signal is really deleted after the failure, features are recomputed, and estimates are compared."""
import sys;sys.path.insert(0,"proj/src");from faults import *
torch.set_num_threads(1);ps,f=folds();NN={k:nets([k],[1,2]) for k in range(5)};S=json.load(open("proj/results/split.json"))["split"];fo=dict(zip(ps,f));R=[]
for p in S["test"][:80]:
    nm=p.split("/")[-1];ref=load(p);d=dict(np.load("proj/data/mgh/"+nm));l,sc=packed(d,ref);N_=len(sc);r=rng(nm,"leak");e=int(N_*r.uniform(.3,.8));z={k:np.array(v) for k,v in d.items()};z["spo2"][e*30:]=0;z["flow"][e*240:]=np.median(z["flow"]);l2,_=packed(z,ref);n=len(l[0])
    for g,nme in((0,"SpO2"),(1,"airflow")):
        a=np.ones((N_,4),bool);a[e:,g]=False;a=a[sc];l3=list(l)
        # only the tested sensor comes from the shortened signal
        from gru import OWN;X=l[0].copy();X[:,OWN==g]=l2[0][:,OWN==g];na=l[1].copy();Z=l[4].copy();Z[:,:,SW==g]=l2[4][:,:,SW==g];l3[0]=X;l3[4]=Z
        x=[rows(q,[("x",a,0)],NN[int(fo[p])])[0] for q in(l,tuple(l3))];R.append(dict(sensor=nme,ahi=ref["ahi"],masked=x[0]["e"]/x[0]["s"],deleted=x[1]["e"]/x[1]["s"]))
R=pd.DataFrame(R)
for g,q in R.groupby("sensor"): d=q.deleted-q.masked;print(g,"patients",len(q),"mean change %.3f, mean absolute change %.3f, largest %.2f events/h; MAE masked %.2f deleted %.2f"%(d.mean(),abs(d).mean(),abs(d).max(),abs(q.masked-q.ahi).mean(),abs(q.deleted-q.ahi).mean()))
