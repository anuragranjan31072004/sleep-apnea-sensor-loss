import glob as _glob, os, pathlib,sys
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = check_figure = lambda *a, **k: None
import pickle,numpy as np,pandas as pd,matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch
import pandas as pd,numpy as np,matplotlib.pyplot as plt
apply_figure_style(sizes=(8,7.5,7),font="Liberation Sans");BL,OR,GR,GY,PU="#0B5FA5","#C8500A","#3A8F6B","#6B6B6B","#7A3E9D";O="proj/paper/"
def save(fig,n,w):
    fig.savefig(O+n+".pdf");fig.savefig(O+n+".png");check_figure(fig,O+n+".png",final_width_in=w,min_pt=6.8)
D=pd.read_parquet("proj/results/cvn_mgh_1-2.parquet");D["E"]=D.e/D.s;S=(("W:S+A+E+C","No loss",GY,"o"),("W:A+E+C","SpO$_2$ lost",OR,"s"),("W:C","Only heart signal left",PU,"D"));rng=np.random.default_rng(7)
fig,(a,b)=plt.subplots(2,1,figsize=(3.3,4.1),layout="constrained")
for sc,n,c,m in S:
    z=D[D.scen==sc].groupby("id").agg(A=("ahi","first"),E=("E","mean"));z["q"]=pd.qcut(z.E,10,labels=False);g=z.groupby("q");x=g.E.mean();y=g.A.mean();e=[np.percentile([v.values[rng.integers(0,len(v),len(v))].mean() for _ in range(1000)],[2.5,97.5]) for _,v in g.A];e=np.array(e).T
    a.errorbar(x,y,yerr=[y-e[0],e[1]-y],fmt=m,ms=3.6,color=c,mfc=c if m!="D" else "white",lw=.9,label=n)
    r2=np.corrcoef(z.A,z.E)[0,1]**2;mu=z.A.mean();z["k"]=pd.cut(z.A,[0,5,10,15,20,30,40,60,200]);g=z.groupby("k",observed=True);x=g.A.mean();o=(z.E-z.A).groupby(z.k,observed=True);y=o.mean();s=1.96*o.sem();b.errorbar(x,y,yerr=s,fmt=m,ms=3.6,color=c,mfc=c if m!="D" else "white",lw=.9);t=np.array([0,78]);b.plot(t,-(1-r2)*(t-mu),"-",color=c,lw=.9,alpha=.75)
a.plot([0,55],[0,55],"--",color="#333333",lw=.8);a.text(42,36.5,"calibrated",fontsize=7,color="#333333");a.set_xlabel("Estimated AHI, mean of each tenth (events/h)");a.set_ylabel("Reference AHI (events/h)");a.set_xlim(-1,56);a.set_ylim(-2,58);a.legend(loc="upper left");b.axhline(0,color="#333333",lw=.6);b.set_xlabel("Reference AHI (events/h)");b.set_ylabel("Estimate − reference\n(events/h)");b.set_xlim(-2,82);b.text(3,-33,"points: observed\nlines: $-(1-R^2)(a-$mean$)$",fontsize=7,va="center");b.set_ylim(-42,14)
panel_letter(a,"a",dx=-.17);panel_letter(b,"b",dx=-.17);save(fig,"fig6",3.4);plt.close(fig)
A=pd.read_csv("proj/results/v5/ath_main.csv");fig,ax=plt.subplots(2,2,figsize=(3.4,3.3),layout="constrained",sharey="row",sharex=True)
for j,(sc,t) in enumerate((("W:S+A+E+C","No sensor lost"),("R","Random failures"))):
    for m,n,c,k in(("two-part","Two-part",OR,"s"),("stricter level","Stricter level",BL,"o")):
        q=A[(A.method==m)&(A.loss==sc)].sort_values("k");p=np.arange(len(q));ax[0,j].errorbar(p,100*q["cov"],yerr=[100*(q["cov"]-q.cov_lo),100*(q.cov_hi-q["cov"])],fmt=k+"-",ms=3.6,color=c,lw=1,label=n);ax[1,j].errorbar(p,q.width,yerr=[q.width-q.width_lo,q.width_hi-q.width],fmt=k+"-",ms=3.6,color=c,lw=1,label=n)
    ax[0,j].axhline(90,color="#333333",lw=.8,ls="--");ax[1,j].set_xticks(p,q.k);ax[0,j].set_title(t);ax[0,j].set_ylim(30,102);ax[1,j].set_ylim(0,52);ax[0,j].set_xlim(-.3,3.3)
ax[0,0].set_ylabel("Patients covered by\nthe 90% interval (%)");ax[1,0].set_ylabel("Mean width\n(events/h)");fig.supxlabel("Scored nights from the new hospital",fontsize=8);ax[0,1].legend(loc="lower right");save(fig,"fig7",3.4)
