"""Other designs of the network, trained under exactly the learning-curve setting (same 390 training patients, same 390 test patients, same loss, same epochs).
usage: arch.py KIND FOLD [SEED] ; kinds: tcn transformer fusion noflag base"""
import sys;sys.path.insert(0,"proj/src");import net2;from cv import *;import math
class TCNBlock(nn.Module):
    def __init__(s,h,d): super().__init__();s.c=nn.Conv1d(h,h,5,padding=2*d,dilation=d);s.p=nn.Conv1d(h,h,1);s.n=nn.GroupNorm(8,h);s.d=nn.Dropout(.2)
    def forward(s,x): return x+s.d(s.p(nn.functional.gelu(s.n(s.c(x)))))
class TCN(nn.Module):
    """dilated residual convolutions, receptive field over one hour"""
    def __init__(s,h): super().__init__();s.b=nn.ModuleList([TCNBlock(h,d) for d in(1,2,4,8,16,1,2,4)]);s.u=nn.Conv1d(h,2*h,1)
    def forward(s,x):
        x=x.transpose(1,2)
        for b in s.b:x=b(x)
        return s.u(x).transpose(1,2),None
class Trans(nn.Module):
    """two pre-norm self-attention layers over the whole night, convolutional position code"""
    def __init__(s,h):
        super().__init__();s.pos=nn.Conv1d(h,h,15,padding=7,groups=h);s.t=nn.ModuleList([nn.TransformerEncoderLayer(h,4,2*h,.2,"gelu",batch_first=True,norm_first=True) for _ in range(2)]);s.c=nn.ModuleList([TCNBlock(h,1) for _ in range(2)]);s.u=nn.Linear(h,2*h)
        s.pad=None
    def forward(s,x):
        x=x+s.pos(x.transpose(1,2)).transpose(1,2)
        for t,c in zip(s.t,s.c):x=t(x,src_key_padding_mask=s.pad);x=c(x.transpose(1,2)).transpose(1,2)
        return s.u(x),None
class NetT(Net2):
    def __init__(s,kind,h=96):
        super().__init__(h);s.kind=kind;s.g=TCN(h) if kind=="tcn" else Trans(h)
    def forward(s,x,m,z):
        if s.kind=="transformer": s.g.pad=(x.abs().sum(-1)+m.sum(-1))==0;s.g.pad[:,0]=False
        return super().forward(x,m,z)
class Fusion(nn.Module):
    """one encoder per sensor; learned weights over the sensors that work (masked attention), then the same recurrent layers"""
    def __init__(s,h=96,c=32):
        super().__init__();s.S=[torch.tensor(np.where(SW==g)[0]) for g in range(4)];own=OWN;s.F=[torch.tensor(np.where(own==g)[0]) for g in range(4)]
        enc=lambda k:nn.Sequential(nn.Conv1d(k,c,7,2,3),nn.BatchNorm1d(c),nn.GELU(),nn.Conv1d(c,c,7,3,3),nn.BatchNorm1d(c),nn.GELU(),nn.Conv1d(c,h,5,5))
        s.c=nn.ModuleList([enc(len(q)) for q in s.S]);s.e=nn.ModuleList([nn.Sequential(nn.Linear(len(q),64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,h)) for q in s.F]);s.w=nn.ModuleList([nn.Linear(h,1) for _ in range(4)]);s.none=nn.Parameter(torch.zeros(h));s.a=nn.GELU();s.m=nn.Linear(h+4,h);s.d=nn.Dropout(.2);s.g=nn.GRU(h,h,2,batch_first=True,bidirectional=True,dropout=.2);s.o=nn.Sequential(nn.Dropout(.2),nn.Linear(2*h,2))
    def forward(s,x,m,z):
        H=[];W=[];zt=z.transpose(1,2)
        for g in range(4): q=s.a(s.c[g](zt[:,s.S[g]]).transpose(1,2)+s.e[g](x[...,s.F[g]]));H.append(q);W.append(s.w[g](q)[...,0])
        H=torch.stack(H,2);W=torch.stack(W,2).masked_fill(m<.5,-1e4);a=torch.softmax(W,2)*(m.sum(-1,keepdim=True)>0);h=(a[...,None]*H).sum(2)*m.sum(-1,keepdim=True).sqrt()
        h=s.a(s.m(s.d(torch.cat([h,m],-1))));h,_=s.g(h);return s.o(h)
class NoFlag(Net2):
    def forward(s,x,m,z): return super().forward(x,torch.ones_like(m),z)
def owner():
    """sensor of each of the 52 epoch features, found by switching sensors off"""
    n=60;X=np.ones((n,len(CUR)),np.float32);na=np.ones((n,4),bool);o=np.zeros(len(CUR),int)
    for g in range(4): a=np.ones((n,4),bool);a[:,g]=False;x,_=masked(X,na,a);o[np.abs(x).sum(0)==0]=g
    return o
OWN=owner()
def make(k): return Net2() if k=="base" else NoFlag() if k=="noflag" else Fusion() if k=="fusion" else NetT(k)
if __name__=="__main__":
    if sys.argv[1]=="base": sys.exit()       # already trained as lc390_k
    torch.set_num_threads(1);kind,k=sys.argv[1],int(sys.argv[2]);sd_=int(sys.argv[3]) if len(sys.argv)>3 else 1;ps,f=folds();TR=[p for p,g in zip(ps,f) if g!=k];o=np.random.default_rng(100+k).permutation(len(TR))
    net2.Net2=lambda:make(kind);print(kind,"parameters",sum(p.numel() for p in make(kind).parameters()),"features per sensor",np.bincount(OWN),flush=True)
    net2.train(f"ar_{kind}_{k}_{sd_}",100*sd_+k,[TR[i] for i in o[:390]],[],**{**KW,"E":24})
