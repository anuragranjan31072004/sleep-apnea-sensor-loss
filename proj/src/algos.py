"""Other algorithms on the same five folds, all trained with sensor loss. usage: algos.py night | lgb FOLD | gru FOLD"""
import sys;sys.path.insert(0,"proj/src");from cv import *;from cvpred import scen;import pandas as pd
ps,F=folds()
TR=lambda k:[(k+j)%5 for j in(2,3,4)]
def NQ(k): q=np.load(f"proj/models/norm{k}.npz");return q["mu"],q["sd"]
def keep(n,nm): return [s for s in scen(n,nm,10) if not s[0].startswith("P")]
def rec(l,s,av,k,fold,**m): n=len(l["y"]);return dict(id=l["id"],ahi=l["ahi"],tst=l["tst"],trt=n/120,scen=s,rep=k,fold=fold,**{f"l{g}":float(1-av[:,g].mean()) for g in range(4)},**m)
def nf(X,na,av):
    a=av&na;o=[]
    for g in range(4):
        q=X[a[:,g]][:,OWN==g]
        if len(q)<20:o.append(np.full(4*(OWN==g).sum(),np.nan))
        else:o.append(np.r_[q.mean(0),q.std(0),np.percentile(q,90,axis=0),np.percentile(q,99,axis=0)])
    return np.concatenate(o+[a.mean(0)]).astype(np.float32)
if __name__=="__main__":
    if sys.argv[1]=="night":
        from sklearn.svm import SVR;from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor;from sklearn.linear_model import RidgeCV;from sklearn.neighbors import KNeighborsRegressor;from sklearn.neural_network import MLPRegressor;from sklearn.pipeline import make_pipeline;from sklearn.preprocessing import StandardScaler;from sklearn.impute import SimpleImputer;import lightgbm as lgb,joblib
        def one(p,fo,k):
            mu,sd=NQ(k)
            d=load(p);X,na=tens(d,mu,sd);n=len(X);r=np.random.default_rng([ord(c) for c in d["id"]]+[5]);T=[nf(X,na,draw(n,r)) for _ in range(8)] if fo!=k else [];E=[(s,c,nf(X,na,a),rec(d,s,a,c,int(fo))) for s,a,c in keep(n,d["id"])] if fo==k else [];return d["ahi"],T,E
        pipe=lambda m:make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),m)
        M={"Ridge regression":lambda:pipe(RidgeCV(np.logspace(0,5,12))),"Support vector regression":lambda:pipe(SVR(C=2,epsilon=.1,gamma=.0008)),"k-nearest neighbours":lambda:pipe(KNeighborsRegressor(15,weights="distance")),"Random forest":lambda:pipe(RandomForestRegressor(200,min_samples_leaf=3,max_features=.2,n_jobs=1,random_state=0)),"Extra trees":lambda:pipe(ExtraTreesRegressor(200,min_samples_leaf=3,max_features=.3,n_jobs=1,random_state=0)),"Gradient boosting, night":lambda:lgb.LGBMRegressor(n_estimators=300,learning_rate=.04,num_leaves=15,colsample_bytree=.3,subsample=.7,subsample_freq=1,n_jobs=1,verbose=-1),"Multilayer perceptron":lambda:pipe(MLPRegressor(hidden_layer_sizes=(64,32),alpha=3,early_stopping=True,random_state=0,max_iter=200))}
        R=[]
        for k in range(5):
            Z=[(one(p,f,k),f) for p,f in zip(ps,F) if f==k or f in TR(k)];X=np.concatenate([np.stack(z[1]) for z,f in Z if f!=k]);y=np.repeat([np.sqrt(z[0]) for z,f in Z if f!=k],8);E=[e for z,f in Z if f==k for e in z[2]];V=np.stack([e[2] for e in E])
            for n,m in M.items():
                t=time.time();h=np.maximum(m().fit(X,y).predict(V),0)**2;R+=[dict(e[3],meth=n,A0=float(a)) for e,a in zip(E,h)];print(k,n,round(time.time()-t),flush=True)
        pd.DataFrame(R).to_parquet("proj/results/alg_night.parquet")
    elif sys.argv[1]=="lgb":
        import lightgbm as lgb;k=int(sys.argv[2]);r=np.random.default_rng(k);T=[load(p) for p,f in zip(ps,F) if f in TR(k)];X=np.concatenate([(d["X"] if j%3==0 else apply(d["X"],draw(len(d["y"]),r,0.)))[j%2::2] for j,d in list(enumerate(T))+list(enumerate(T,1))]).astype(np.float32)
        y=np.concatenate([d["y"][j%2::2] for j,d in list(enumerate(T))+list(enumerate(T,1))]);s=np.concatenate([d["sl"][j%2::2] for j,d in list(enumerate(T))+list(enumerate(T,1))]).astype(int);del T
        pa=dict(learning_rate=.08,num_leaves=63,min_data_in_leaf=200,feature_fraction=.3,bagging_fraction=.6,bagging_freq=1,lambda_l2=5,max_bin=63,num_threads=int(os.environ.get("TH","2")),verbosity=-1,seed=1);t=time.time();D=lgb.Dataset(X,y,params=pa,free_raw_data=False).construct();m=lgb.train({**pa,"objective":"poisson"},D,350);D2=lgb.Dataset(X,s,reference=D,params=pa);m2=lgb.train({**pa,"objective":"binary"},D2,250);print("fit",k,round(time.time()-t),flush=True);del X,D,D2;R=[]
        for p,f in zip(ps,F):
            if f!=k:continue
            d=load(p);SC=keep(len(d["y"]),d["id"]);V=np.concatenate([apply(d["X"],a) for _,a,_ in SC]);e=m.predict(V).reshape(len(SC),-1).sum(1);z=m2.predict(V).reshape(len(SC),-1).sum(1)/120;R+=[rec(d,s_,a,kk,k,meth="Gradient boosting, epoch",A0=float(e[i]/z[i])) for i,(s_,a,kk) in enumerate(SC)]
        pd.DataFrame(R).to_parquet(f"proj/results/alg_lgb{k}.parquet");print("done",k,round(time.time()-t))
    else:
        k=int(sys.argv[2]);mu,sd=NQ(k);torch.set_num_threads(1);torch.manual_seed(k);r=np.random.default_rng(k);g=lambda p:(lambda d:(*tens(d,mu,sd),d["y"].astype(np.float32),d["sl"].astype(np.float32)))(load(p));T=[g(p) for p,f in zip(ps,F) if f in TR(k)];net=Net();E=20;B=12;st=len(T)//B;opt=torch.optim.AdamW(net.parameters(),3e-3,weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=E*st,pct_start=.15);t=time.time()
        for ep in range(E):
            net.train();o=r.permutation(len(T));o=sorted(o[:st*B],key=lambda i:len(T[i][0])+r.random()*150);bs=[o[i*B:(i+1)*B] for i in range(st)];r.shuffle(bs)
            for b in bs:X,M,Y,S,W=batch([T[i] for i in b],[draw(len(T[i][0]),r) for i in b]);l=loss(net(X,M),Y,S,W);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
            print(k,ep,round(time.time()-t),flush=True)
        net.eval();R=[]
        for p,f in zip(ps,F):
            if f!=k:continue
            d=load(p);X,na=tens(d,mu,sd);SC=keep(len(X),d["id"]);XM=[masked(X,na,a) for _,a,_ in SC]
            with torch.no_grad():o=net(torch.from_numpy(np.stack([q[0] for q in XM])),torch.from_numpy(np.stack([q[1] for q in XM])))
            e=(nn.functional.softplus(o[...,0])+1e-4).sum(1).numpy();z=torch.sigmoid(o[...,1]).sum(1).numpy()/120;R+=[rec(d,s_,a,kk,k,meth="Recurrent network",A0=float(e[i]/z[i])) for i,(s_,a,kk) in enumerate(SC)]
        pd.DataFrame(R).to_parquet(f"proj/results/alg_gru{k}.parquet");print("done",k)
