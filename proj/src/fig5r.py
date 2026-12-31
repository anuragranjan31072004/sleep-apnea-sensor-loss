import glob as _glob, os, pathlib,sys
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = check_figure = lambda *a, **k: None
import pickle,numpy as np,pandas as pd,matplotlib.pyplot as plt;from matplotlib.patches import FancyBboxPatch
apply_figure_style(sizes=(8,7.5,7),font="Liberation Sans");O="proj/paper/";V="proj/results/v4/";BL,OR,GR,GY,PU="#0B5FA5","#C8500A","#3A8F6B","#6B6B6B","#7A3E9D"
def save(fig,n,w=3.5): fig.savefig(O+n+".pdf");fig.savefig(O+n+".png");check_figure(fig,O+n+".png",final_width_in=w,min_pt=6.8);plt.close(fig)
U=pd.read_csv(V+"uncertainty_methods.csv");U=U[(U.level==.9)&(U.method=="ignore")].set_index("scenario");R=pd.read_csv(V+"robust.csv");A=R[R.method=="two-part"].set_index("scenario");Bq=R[R.method=="robust"].set_index("scenario");NM=[("W:S+A+E+C","No loss"),("W:S+E+C","Airflow, all night"),("W:S+A+C","Effort, all night"),("W:A+E+C","SpO$_2$, all night"),("W:C","All but ECG"),("R","Random times*"),("INT","Many short gaps*"),("MCAR","3 h, random*"),("MAR","3 h, most movement*"),("MNAR-ev","3 h, most events*"),("MNAR-sev","More often if severe"),("S3-random","SpO$_2$ 3 h, random"),("S3-most","SpO$_2$ 3 h, most events"),("M","Real monitor dropout")]
fig,a=plt.subplots(figsize=(3.45,3.15),layout="constrained");y=np.arange(len(NM))[::-1]
for D_,l,c,m,dx in((U,"Ignores the loss",GR,"^",.0),(A,"Two-part",OR,"s",.17),(Bq,"Stricter level",BL,"o",-.17)):
    q=[(100*D_.loc[s,"cov"],100*D_.loc[s,"cov_lo"],100*D_.loc[s,"cov_hi"],yy) for (s,_),yy in zip(NM,y) if s in D_.index];q=np.array(q);a.errorbar(q[:,0],q[:,3]+dx,xerr=[q[:,0]-q[:,1],q[:,2]-q[:,0]],fmt=m,color=c,ms=3.4,capsize=1.5,elinewidth=.8,label=l)
a.axvline(90,color=GY,lw=.8,ls="--",zorder=0);a.set_yticks(y,[n for _,n in NM]);a.set_xlabel("Patients covered by the 90% interval (%)");a.set_xlim(37,100);a.legend(loc="lower left",handletextpad=.2,borderaxespad=.1,bbox_to_anchor=(0,.02));save(fig,"fig5")