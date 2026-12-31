"""Loads the ten corrected networks with their own feature scaling and runs one synthetic night through each."""
import sys;sys.argv=["x"];sys.path.insert(0,"proj/src")
import torch;from cvpred import nets,Net2,NC,CUR
torch.set_num_threads(1);torch.manual_seed(0)
print("parameters",sum(p.numel() for p in Net2().parameters()))
x=torch.randn(1,960,len(CUR));m=torch.ones(1,960,4);z=torch.randn(1,960*30,NC)
with torch.no_grad():
    for k in range(5):
        for s in(1,2):print("fold",k,"seed",s,"output",tuple(nets([k],[s])[0](x,m,z).shape))
