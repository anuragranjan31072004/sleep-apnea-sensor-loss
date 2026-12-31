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
apply_figure_style(sizes=(8,7.5,7),font="Liberation Sans"); SH=pd.read_parquet("proj/results/shrink3.parquet");F3=pickle.load(open("proj/results/fig3data.pkl","rb"));SP=pickle.load(open("proj/results/shapley.pkl","rb"))["patient"];U=pickle.load(open("proj/results/eval3_sites_1-2.pkl","rb"))
BL,OR,GR,GY,PU="#0B5FA5","#C8500A","#3A8F6B","#6B6B6B","#7A3E9D"; O="proj/paper/"; CLS=["< 5\n(n=%d)","5–15\n(n=%d)","15–30\n(n=%d)","≥ 30\n(n=%d)"]
k=np.digitize(SP.ahi,[5,15,30]); CLS=[c%(k==j).sum() for j,c in enumerate(CLS)]
def save(fig,n,w):
    fig.savefig(O+n+".pdf"); fig.savefig(O+n+".png"); check_figure(fig,O+n+".png",final_width_in=w,min_pt=6.8)
# Fig 1 pipeline
fig,ax=plt.subplots(figsize=(3.4,2.75)); ax.set_xlim(0,100); ax.set_ylim(2,100); ax.axis("off")
def box(x,y,w,h,t,c="#EEF3F8",e=BL): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.8",fc=c,ec=e,lw=.9)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7.3,linespacing=1.15)
def ar(x0,y0,x1,y1): ax.annotate("",(x1,y1),(x0,y0),arrowprops=dict(arrowstyle="-|>",lw=.9,color="#333333",shrinkA=0,shrinkB=0,mutation_scale=8))
for i,t in enumerate(["SpO$_2$","Airflow","Effort\nbelts","Heart\n(ECG)"]): box(1+25*i,88,22,11,t); ar(12+25*i,88,12+25*i,82)
box(1,63,97,19,"Convolutional-recurrent network,\ntrained with random sensor loss\n→ estimated AHI, share of night lost per sensor"); ar(24,63,24,56); ar(75,63,75,56)
box(1,34,46,22,"Loss part\nlearned from complete\nnights, no scoring",c="#EAF4EF",e=GR); box(52,34,46,22,"Complete-night part\nlearned from a few\nscored nights",c="#F4F4F4",e=GY); ar(24,34,36,27); ar(75,34,63,27)
box(1,8,97,19,"90% or 98% interval, then one of three reports:\nAHI ≥ 15   |   AHI < 15   |   repeat the test",c="#FCEFE6",e=OR)
save(fig,"fig1",3.5); plt.close(fig)
# Fig 3 severity compression
fig,(a,b)=plt.subplots(2,1,figsize=(3.3,3.15),layout="constrained",height_ratios=[1,1.02])
US="Convolutional-recurrent network"; LIN=["Ridge regression","Support vector regression"]
g=SH[~SH.meth.isin([US,*LIN])]; a.plot(g.R2,g.slope,"o",ms=3,mfc="#C9C9C9",mec="#7A7A7A",mew=.5,ls="none",label="Other algorithms")
g=SH[SH.meth.isin(LIN)]; a.plot(g.R2,g.slope,"^",ms=3.6,mfc="white",mec=GR,mew=.9,ls="none",label="Ridge and support vectors")
g=SH[SH.meth==US]; a.plot(g.R2,g.slope,"s",ms=4,mfc=BL,mec=BL,ls="none",label="Network used")
a.plot([0,1],[0,1],"-",color="#333333",lw=.8,zorder=0); a.text(.98,.1,"line: slope = $R^2$",ha="right",color="#333333",fontsize=7.5)
a.set_xlim(.0,1.03);a.set_ylim(-.04,1.3);a.set_xlabel("$R^2$ between estimated and reference AHI");a.set_ylabel("Slope of estimate\non reference");a.legend(loc="upper left",handletextpad=.2,borderaxespad=.1,labelspacing=.25)
S_=[("W:S+A+E+C","No loss","#333333","o","-"),("W:A+E+C","SpO$_2$ lost",OR,"s","-"),("W:C","Only heart signal left",PU,"D",":")]
b.axhline(0,color=GY,lw=.8,zorder=0)
for i,(s,l,c,m,ls) in enumerate(S_):
    v=np.array([F3["B"][s,j] for j in range(4)]); x=np.arange(4)+(i-1)*.11; b.errorbar(x,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt=m+ls,color=c,ms=4,lw=1,capsize=2,elinewidth=.9,label=l)
b.set_xticks(range(4),CLS); b.set_xlabel("Reference AHI (events/h)");b.set_ylabel("Estimate − ref.\n(events/h)");b.legend(loc="lower left",handletextpad=.4,borderaxespad=.1);b.set_ylim(-19,11)
panel_letter(a,"a",dx=-.16);panel_letter(b,"b",dx=-.16); save(fig,"fig3",3.5); plt.close(fig)
# Fig 2 Shapley by severity; Dublin
fig,a=plt.subplots(figsize=(3.3,1.8),layout="constrained")
r=np.random.default_rng(7)
for i,(g_,l,c,h) in enumerate((("SpO2","SpO$_2$",OR,""),("Effort","Effort",BL,"////"),("Airflow","Airflow",GR,""),("Heart","Heart",PU,"...."))):
    m=[];e=[]
    for j in range(4): v=SP[g_].values[k==j];t=v[r.integers(0,len(v),(2000,len(v)))].mean(1);m.append(v.mean());e.append(np.abs(np.percentile(t,[2.5,97.5])-v.mean()))
    a.bar(np.arange(4)+(i-1.5)*.2,m,.18,color=c if not h else "white",edgecolor=c,hatch=h,lw=.8,yerr=np.array(e).T,error_kw=dict(lw=.8,capsize=1.5,ecolor="#222222"),label=l)
a.axhline(0,color="#333333",lw=.8); a.set_xticks(range(4),CLS); a.set_xlabel("Reference AHI (events/h)"); a.set_ylabel("Contribution to the\nestimate (events/h)"); a.legend(loc="upper left",handletextpad=.4,borderaxespad=.1,ncols=2,columnspacing=1); a.set_ylim(-8,13)
save(fig,"fig2",3.5); plt.close(fig)
# Fig 4 missed patients against repeats
from collections import defaultdict
T=pickle.load(open("proj/results/review_curves.pkl","rb"));fig,ax=plt.subplots(1,2,figsize=(3.4,2.0),sharey=True,layout="constrained")
def pt(q,s): g=q.loc[s];p=g.ahi>=15;return 100*g.rep.astype(float).mean(),100*g.miss.astype(float)[p].mean()
for a,s,t in zip(ax,("R","W:A+E+C"),("Random failures","SpO$_2$ lost all night")):
    for n,l,c,m,ls in(("hours-SA","Hours rule, 2–6 h",GY,"^",":"),("ign","Ignores the loss",OR,"s","--"),("two","Two-part (proposed)",BL,"o","-")):
        K=sorted(x for x in T if x[0]==n)
        if n=="hours-SA" and s!="R": continue
        v=np.array([pt(T[x],s) for x in K]);a.plot(v[:,0],v[:,1],m+ls,color=c,ms=3,lw=1,label=l)
        if n!="hours-SA": q=pt(T[n,.1],s);a.plot(*q,m,ms=7,mfc="none",mec="#222222",mew=.8)
    a.set_title(t);a.set_xlabel("Repeat tests (%)");a.set_ylim(-.2,9.8);a.set_xlim(0,70 if s=="R" else 52)
ax[0].plot(*pt(T["hours-SA",4],"R"),"^",ms=6,mfc="none",mec="#222222");ax[0].annotate("4 h",pt(T["hours-SA",4],"R"),(48,4.4),fontsize=7)
ax[0].set_ylabel("Incorrect negative\nreport rate (%)");h,l=ax[0].get_legend_handles_labels();fig.legend(h,l,loc="outside lower center",ncols=2,handletextpad=.4,columnspacing=1);panel_letter(ax[0],"a",dx=-.2,dy=1.03);panel_letter(ax[1],"b",dx=-.08,dy=1.03)
save(fig,"fig4",3.5)
