"""Second version of the network: 1-Hz convolutional front end + 30-s features + bidirectional GRU, trained with sensor loss.
usage: net2.py TAG SEED TRAINLIST.json(EPOCHS, night-loss weight as options)"""
import sys;sys.path.insert(0,"proj/src");from gru import *;from sec import OW as SW
NC=15
class Net2(nn.Module):
    def __init__(s,h=96,c=48):
        super().__init__();s.c1=nn.Conv1d(NC+4,c,7,2,3);s.c2=nn.Conv1d(c,c,7,3,3);s.c2b=nn.Conv1d(c,c,5,1,2);s.c3=nn.Conv1d(c,h,5,5);s.n1=nn.BatchNorm1d(c);s.n2=nn.BatchNorm1d(c);s.n3=nn.BatchNorm1d(c);s.a=nn.GELU()
        s.e=nn.Sequential(nn.Linear(len(CUR)+4,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,h));s.d=nn.Dropout(.2);s.p=nn.MaxPool1d(5)
        s.m=nn.Linear(2*h+c,h);s.g=nn.GRU(h,h,2,batch_first=True,bidirectional=True,dropout=.2);s.o=nn.Sequential(nn.Dropout(.2),nn.Linear(2*h,2))
    def forward(s,x,m,z):                     # z: (B, n*30, 15) masked
        mm=m.repeat_interleave(30,1);q=torch.cat([z,mm],-1).transpose(1,2);q=s.a(s.n1(s.c1(q)));q=s.a(s.n2(s.c2(q)));q=q+s.a(s.n3(s.c2b(q)));q=torch.cat([s.c3(q),s.p(q)],1).transpose(1,2)
        h=s.a(s.m(s.d(torch.cat([s.a(q),s.a(s.e(torch.cat([x,m],-1)))],-1))));h,_=s.g(h);return s.o(h)
def night(p,mu,sd):
    f=np.load(p);sc=f["scored"];d=load(p);X,na=tens(d,mu,sd);n=len(sc);Z=np.load(p.replace("feat","sec").replace(".npz",".npy"))[:n*30].reshape(n,30,NC)[sc]
    return X,na,d["y"].astype(np.float32),d["sl"].astype(np.float32),Z,d["ahi"],d["id"],d["tst"]
def bat(L,avs):
    n=max(len(l[0]) for l in L);B=len(L);X=np.zeros((B,n,len(CUR)),np.float32);M=np.zeros((B,n,4),np.float32);Y=np.zeros((B,n),np.float32);S=np.zeros((B,n),np.float32);W=np.zeros((B,n),np.float32);Z=np.zeros((B,n,30,NC),np.float32);A=np.zeros(B,np.float32)
    for i,(l,av) in enumerate(zip(L,avs)):
        k=len(l[0]);X[i,:k],M[i,:k]=masked(l[0],l[1],av);Z[i,:k]=l[4]*(av&l[1])[:,None,SW];Y[i,:k]=l[2];S[i,:k]=l[3];W[i,:k]=1;A[i]=l[5]
    return [torch.from_numpy(q) for q in(X,M,Z.reshape(B,n*30,NC),Y,S,W,A)]
def lossn(o,Y,S,W,A,k):
    l=loss(o,Y,S,W)
    if k:
        lam=nn.functional.softplus(o[...,0])+1e-4;h=(lam*W).sum(1)/((torch.sigmoid(o[...,1])*W).sum(1)/120+.05);l=l+k*nn.functional.smooth_l1_loss(torch.sqrt(h),torch.sqrt(A),beta=.5)
    return l
def draw(n,r,full=.25):
    u=r.random();return np.ones((n,4),bool) if u<full else whole(n,MASKS[r.integers(15)]) if u<full+(1-full)*.6 else rand_loss(n,r)
def train(tag,seed,TR,VA,E=20,B=12,k=.05,full=.25,lr=3e-3,log=True):
    torch.manual_seed(seed);r=np.random.default_rng(seed);q=np.load("proj/models/gru_norm.npz");mu,sd=q["mu"],q["sd"]
    T=[night(p,mu,sd) for p in TR];U=[night(p,mu,sd) for p in VA];net=Net2();st=len(T)//B;opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=2e-2);sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=E*st,pct_start=.15);t0=time.time()
    for ep in range(E):
        net.train();o=r.permutation(len(T));o=sorted(o[:st*B],key=lambda i:len(T[i][0])+r.random()*150);bs=[o[i*B:(i+1)*B] for i in range(st)];r.shuffle(bs);tl=0
        for b in bs:
            X,M,Z,Y,S,W,A=bat([T[i] for i in b],[draw(len(T[i][0]),r,full) for i in b]);l=lossn(net(X,M,Z),Y,S,W,A,k);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step();tl+=float(l)/st
        if log and U and(ep%4==3 or ep==E-1):print(tag,ep,"train %.4f"%tl,val(net,U),round(time.time()-t0),flush=True)
        elif log:print(tag,ep,"%.4f"%tl,round(time.time()-t0),flush=True)
    torch.save(net.state_dict(),f"proj/models/{tag}.pt");return net
def predict(net,U,masks,B=16):
    net.eval();o=[]
    with torch.no_grad():
        for i in range(0,len(U),B):
            L=U[i:i+B];X,M,Z,Y,S,W,A=bat(L,[masks(len(l[0]),l[6]) for l in L]);q=net(X,M,Z);e=((nn.functional.softplus(q[...,0])+1e-4)*W).sum(1);s=(torch.sigmoid(q[...,1])*W).sum(1)/120;o.append(torch.stack([e,s],1).numpy())
    return np.concatenate(o)
def val(net,U):
    a=np.array([u[5] for u in U]);r=[]
    for m in((1,1,1,1),(0,1,1,1)): h=predict(net,U,lambda n,i:whole(n,m));h=h[:,0]/h[:,1];r.append((round(abs(h-a).mean(),2),round((sev(h)==sev(a)).mean(),3)))
    return r
if __name__=="__main__":
    torch.set_num_threads(int(os.environ.get("TH","2")));S=json.load(open("proj/results/split.json"))["split"];kw=dict(x.split("=") for x in sys.argv[3:]);kw={a:float(b) if "." in b else int(b) for a,b in kw.items()}
    train(sys.argv[1],int(sys.argv[2]),S["train"],S["tune"],**kw)
