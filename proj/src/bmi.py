"""Body mass index and signed error, Dublin (25) and Apnea-ECG (32 persons). usage: bmi.py FOLDER with SubjectDetails.xls and additional-information.txt from PhysioNet"""
import sys;F=sys.argv[1];sys.path.insert(0,"proj/src");sys.argv=["x","1-2"]
from eval3 import *;from scipy import stats;import re
X=pd.read_excel(F+"/SubjectDetails.xls");c=[x for x in X.columns if "BMI" in str(x).upper()][0];X["id"]=X["Study Number"].astype(str).str.strip().str.lower();U=rd("ucd")
key=lambda s:re.sub(r"\D","",s)[-3:];b={key(i):v for i,v in zip(X.id,X[c].astype(float))}
def pc(x,y,z):
    r=[stats.rankdata(v) for v in(x,y,z)];Z=np.c_[np.ones(len(x)),r[2]];e=[v-Z@np.linalg.lstsq(Z,v,rcond=None)[0] for v in r[:2]];q=np.corrcoef(*e)[0,1];n=len(x);t=q*np.sqrt((n-3)/(1-q*q));return round(q,3),round(2*stats.t.sf(abs(t),n-3),3)
for s in(FULL,"W:A+E+C"):
    g=U[U.scen==s].assign(b=lambda d:d.A0-d.ahi,m=lambda d:d.id.map(lambda i:b.get(key(i))));print("Dublin",s,g.m.notna().sum(),"rho",stats.spearmanr(g.m,g.b),"partial",pc(g.m,g.b,g.ahi))
R={}
for l in open(F+"/additional-information.txt"):
    q=l.split()
    if q and re.match(r"^[abcx]\d\d$",q[0]) and len(q)>=12:R[q[0]]=float(q[11])/(float(q[10])/100)**2
A=rd("apecg");g=A[A.scen=="W:C"].copy();g["m"]=g.id.map(R);g["e"]=g.A0-g.ahi;p=g.dropna(subset=["m"]).groupby("sub")[["m","e","ahi"]].mean();print("Apnea-ECG persons",len(p),"rho",stats.spearmanr(p.m,p.e),"partial",pc(p.m,p.e,p.ahi))
