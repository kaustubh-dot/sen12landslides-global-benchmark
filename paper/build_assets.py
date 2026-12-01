"""Rebuild paper tables and publication figures from retained experiment evidence.

Run from the repository root with python paper/build_assets.py. No training or inference runs.
"""
from pathlib import Path
import base64
import csv
import hashlib
import io
import json
import os
import re

os.environ.setdefault("MPLCONFIGDIR", "/tmp/btp-paper-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
BASE = ROOT / "results/architecture_study"
FIG = OUT / "figures"
TAB = OUT / "tables"
EVID = ROOT / "results/metadata"
for p in (FIG, TAB, EVID):
    p.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.1, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "savefig.dpi": 300, "figure.facecolor": "white",
})
BLUE, MID, GREEN, RED, GRAY = "#0F4D92", "#3775BA", "#42949E", "#B64342", "#767676"
COLORS = {"control": GRAY, "context_attention": BLUE, "context_dw3": GREEN, "early_partial": "#9A4D8E"}
LABELS = {"control": "U-TAE control", "context_attention": "Spatial attention", "context_dw3": "3 × 3 context", "early_partial": "Partial encoder"}

def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=.035)
    if name == "accuracy_cost":
        fig.savefig(ROOT / "docs/accuracy_cost.png", bbox_inches="tight", pad_inches=.035)
    plt.close(fig)

def tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")

def pm(row, metric="IoU", sd="sample_sd", digits=3):
    return f"{100*row[f'{metric}_mean']:.{digits}f} $\\pm$ {100*row[f'{metric}_{sd}']:.{digits}f}"

cost = pd.read_csv(BASE / "accuracy_cost_comparison.csv")
runs = pd.read_csv(BASE / "global_runs.csv")
regions = pd.read_csv(BASE / "regional_summary.csv")
macro = pd.read_csv(BASE / "regional_macro_summary.csv")
paired = pd.read_csv(BASE / "paired_runs.csv")
manifest_rows=list(csv.DictReader((BASE / "checkpoints.csv").open()))
for item in manifest_rows:
    item["seed"]=int(item["seed"])
    item["checkpoint_epoch_zero_based"]=int(item["checkpoint_epoch_zero_based"])
    item["best_val_iou"]=float(item["best_val_iou"])
manifest={"runs":manifest_rows}
orig = cost[cost.study == "full_confirm_20261111"]
sel = ["control", "context_attention", "context_dw3", "early_partial"]
indexed = cost.set_index("display_name")
assert len(orig) == 26 and len(cost) == 28
assert len(runs) == 83 and cost.seed_count.sum() == 83
assert (cost.seed_count == 3).sum() == 27
assert set(runs[runs.display_name == "ltae_heads8"].seed) == {42, 123}
assert len(regions) == 28*13
for _, r in runs.iterrows():
    assert abs(r.IoU - r.TP / (r.TP+r.FP+r.FN)) < 1e-12
    assert r.pixels == 998*128*128 and r.positive_pixels == 604208

receipts=[]
for p in sorted((ROOT / "results").rglob("*.csv")):
    receipts.append({"source":str(p.relative_to(ROOT)),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
(EVID / "source_manifest.json").write_text(json.dumps(receipts,indent=2)+"\n")

# Full measured architecture table, sorted by mean IoU with failed cohort last.
order = cost.sort_values(["seed_count", "IoU_mean"], ascending=[False, False])
rows = []
for _, r in order.iterrows():
    name = tex(r.display_name)
    if r.seed_count == 2:
        name += r"$^{\dagger}$"
    rows.append(f"\\texttt{{{name}}} & {r.seed_count} & {pm(r)} & {r.paired_IoU_delta_pp:+.3f} & "
                f"{100*r.AP_mean:.3f} & {r.parameters/1e6:.3f} & {r.counted_forward_GFLOPs:.3f} & {r.synthetic_mean_batch_ms:.3f} \\\\")
(TAB / "all_architectures.tex").write_text("\n".join(rows)+"\n")

rows=[]
for name in sel:
    r=indexed.loc[name]
    rows.append(f"\\texttt{{{tex(name)}}} & {pm(r)} & {pm(r,'F1')} & {pm(r,'AP')} & {pm(r,'Precision')} & {pm(r,'Recall')} \\\\")
(TAB / "selected_metrics.tex").write_text("\n".join(rows)+"\n")

rows=[]
for seed in (42,123,777):
    for name in sel:
        r=runs[(runs.display_name==name)&(runs.seed==seed)].iloc[0]
        ck=next(v for v in manifest['runs'] if v['study']=="full_confirm_20261111" and v['variant']==name and v['seed']==seed)
        baseline=runs[(runs.display_name=="control")&(runs.seed==seed)].iloc[0]
        rows.append(f"{seed} & \\texttt{{{tex(name)}}} & {ck['checkpoint_epoch_zero_based']+1} & {100*ck['best_val_iou']:.3f} & {100*r.IoU:.3f} & {100*(r.IoU-baseline.IoU):+.3f} & {100*r.AP:.3f} \\\\")
(TAB / "seed_metrics.tex").write_text("\n".join(rows)+"\n")

regnames={"chimanimani":"Chimanimani", "china":"China", "dominicamaria":"Dominica Maria", "hiroshima":"Hiroshima", "hokkaido":"Hokkaido", "indonesia":"Indonesia", "italy":"Italy", "itogon":"Itogon", "kyrgyzstan1":"Kyrgyzstan 1", "kyrgyzstan2":"Kyrgyzstan 2", "newzealand":"New Zealand", "thrissur":"Thrissur", "usa":"USA"}
dist=pd.read_csv(ROOT / "results/dataset/inventories.csv").set_index("region")
rows=[]
for inventory in regnames:
    vals=[]
    for name in sel:
        r=regions[(regions.display_name==name)&(regions.inventory==inventory)].iloc[0]
        vals.append(pm(r, digits=2))
    delta=100*(regions[(regions.display_name=="context_attention")&(regions.inventory==inventory)].iloc[0].IoU_mean-regions[(regions.display_name=="control")&(regions.inventory==inventory)].iloc[0].IoU_mean)
    rows.append(f"{regnames[inventory]} & {dist.loc[inventory,'test_samples']} & "+" & ".join(vals)+f" & {delta:+.2f} \\\\")
(TAB / "regions.tex").write_text("\n".join(rows)+"\n")

rows=[]
for name in sel:
    r=macro[macro.display_name==name].iloc[0]
    rows.append(f"\\texttt{{{tex(name)}}} & {pm(r, digits=3)} & {pm(r,'F1',digits=3)} & {pm(r,'AP',digits=3)} \\\\")
(TAB / "macro.tex").write_text("\n".join(rows)+"\n")

historical=pd.read_csv(ROOT / "results/historical/benchmark_summary.csv")
final=pd.read_csv(ROOT / "results/historical/final_global_summary.csv")
rows=[]
for old, new in [("ConvGRU","convgru"),("U-ConvLSTM","unet_convlstm"),("3D U-Net","unet3d"),("U-TAE","utae")]:
    h=historical[historical.model==old].iloc[0]
    f=final[(final.cohort=="final")&(final.model==new)].iloc[0]
    rows.append(f"{old} & {pm(h,sd='std',digits=2)} & {pm(f,sd='std',digits=2)} & {pm(f,'F1',sd='std',digits=2)} & {pm(f,'AP',sd='std',digits=2)} \\\\")
(TAB / "historical.tex").write_text("\n".join(rows)+"\n")

# Dataset support: patch balance and class prevalence.
fig,axs=plt.subplots(1,2,figsize=(7.16,3.0),gridspec_kw={"width_ratios":[1.9,1]})
names=list(regnames)
y=np.arange(len(names))
left=np.zeros(len(names))
for key,color,label,hatch in [("train_samples",MID,"Train",""),("val_samples","#AADCA9","Validation","//"),("test_samples","#E9A6A1","Test","..")]:
    val=dist.loc[names,key].values
    axs[0].barh(y,val,left=left,color=color,edgecolor="#272727",linewidth=.5,label=label,hatch=hatch)
    left+=val
axs[0].set_yticks(y,[regnames[n] for n in names]);axs[0].invert_yaxis()
axs[0].set_xlabel("Patches");axs[0].set_title("(a) Inventory support",loc="left")
axs[0].legend(loc="lower right",fontsize=7)
positives=np.array([2000809,490835,604208]);totals=np.array([52297728,13074432,16351232])
axs[1].bar([0,1,2],100*positives/totals,color=[MID,"#AADCA9","#E9A6A1"],edgecolor="#272727",linewidth=.6)
for i,v in enumerate(100*positives/totals):axs[1].text(i,v+.08,f"{v:.3f}%",ha="center",fontsize=8)
axs[1].set_xticks([0,1,2],["Train","Val.","Test"]);axs[1].set_ylim(0,4.5)
axs[1].set_ylabel("Landslide pixels (%)");axs[1].set_title("(b) Class prevalence",loc="left")
fig.tight_layout(pad=.8);save(fig,"dataset_support")

# Complete ranking, each dot with sample SD. Two-seed case remains explicit.
fig,ax=plt.subplots(figsize=(7.16,6.0))
rank=order.reset_index(drop=True)
for i,r in rank.iterrows():
    color=COLORS.get(r.display_name, "#3775BA" if r.study.startswith("stable") else "#CFCECE")
    ax.errorbar(100*r.IoU_mean,i,xerr=100*r.IoU_sample_sd,fmt='D' if r.seed_count==2 else 'o',color=color,ecolor=color,markeredgecolor="#272727",markeredgewidth=.4,capsize=2,markersize=4.5,elinewidth=1.1)
    ax.text(50.2,i,f"{100*r.IoU_mean:.3f}",va="center",fontsize=7.2)
ax.axvline(100*indexed.loc['control'].IoU_mean,color=GRAY,ls="--",lw=1)
ax.set_yticks(np.arange(len(rank)),[r.display_name+(" [2 seeds]" if r.seed_count==2 else "") for _,r in rank.iterrows()])
ax.invert_yaxis();ax.set_xlim(43.8,51.2);ax.set_xlabel("Held-out landslide IoU (%), mean ± sample SD")
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
fig.tight_layout(pad=.8);save(fig,"architecture_ranking")

# Accuracy against arithmetic and latency. All complete cohorts shown.
fig,axs=plt.subplots(1,2,figsize=(7.16,3.0))
primary=cost[cost.seed_count==3]
for ax,col,label in [(axs[0],'counted_forward_GFLOPs','Counted forward GFLOPs / sequence'),(axs[1],'synthetic_mean_batch_ms','Synthetic FP32 latency (ms / sequence)')]:
    ax.scatter(primary[col],100*primary.IoU_mean,s=22,c="#CFCECE",edgecolors="#767676",linewidth=.5,zorder=2)
    for name in sel:
        r=indexed.loc[name]
        ax.scatter(r[col],100*r.IoU_mean,s=42,c=COLORS[name],edgecolors="#272727",linewidth=.5,zorder=3,label=LABELS[name])
    ax.set_xlabel(label);ax.set_ylabel("Test IoU (%)");ax.set_ylim(44.8,49.1)
    ax.axhline(100*indexed.loc['control'].IoU_mean,color=GRAY,ls=':',lw=.8)
axs[0].set_title("(a) Arithmetic cost",loc="left");axs[1].set_title("(b) Measured kernel latency",loc="left")
axs[0].annotate("Partial encoder",(24.953,47.780),xytext=(19,48.55),fontsize=7,arrowprops={"arrowstyle":"-","lw":.6})
axs[0].annotate("Spatial attention",(47.514,48.105),xytext=(31,48.75),fontsize=7,arrowprops={"arrowstyle":"-","lw":.6})
fig.legend(*axs[1].get_legend_handles_labels(),loc="lower center",ncol=4,fontsize=7,bbox_to_anchor=(.5,-.015))
fig.tight_layout(pad=.8,rect=(0,.09,1,1));save(fig,"accuracy_cost")

# Seed differences and distinct pooled/equal-region objectives.
fig,axs=plt.subplots(1,2,figsize=(7.16,2.8))
for j,name in enumerate(sel[1:]):
    d=[]
    for seed in (42,123,777):
        a=runs[(runs.display_name==name)&(runs.seed==seed)].iloc[0]
        b=runs[(runs.display_name=='control')&(runs.seed==seed)].iloc[0]
        d.append(100*(a.IoU-b.IoU))
    axs[0].plot([0,1,2],d,marker=['o','s','^'][j],color=COLORS[name],lw=1.2,label=LABELS[name])
axs[0].set_xticks([0,1,2],[42,123,777]);axs[0].axhline(0,color=GRAY,ls=':',lw=.8)
axs[0].set_xlabel("Training seed");axs[0].set_ylabel("Paired IoU difference (pp)")
axs[0].set_title("(a) Gains vary by seed",loc="left")
for i,name in enumerate(sel):
    m=macro[macro.display_name==name].iloc[0]
    axs[1].plot([0,1],[100*indexed.loc[name].IoU_mean,100*m.IoU_mean],marker=['o','s','^','D'][i],color=COLORS[name],lw=1.1,label=LABELS[name])
axs[1].set_xticks([0,1],["Pixel pooled","Equal inventory"]);axs[1].set_xlim(-.15,1.15)
axs[1].set_ylabel("Test IoU (%)");axs[1].set_title("(b) Aggregation changes ranking",loc="left")
fig.legend(*axs[1].get_legend_handles_labels(),loc='lower center',ncol=4,fontsize=7,bbox_to_anchor=(.5,-.02))
fig.tight_layout(pad=.8,rect=(0,.10,1,1));save(fig,"seed_and_macro")

# Regional absolute IoU and differences with exact values in the corresponding table.
matrix=np.array([[100*regions[(regions.display_name==name)&(regions.inventory==inv)].iloc[0].IoU_mean for name in sel] for inv in names])
fig,axs=plt.subplots(1,2,figsize=(7.16,4.4),gridspec_kw={"width_ratios":[1.25,1]})
im=axs[0].imshow(matrix,cmap='Blues',vmin=10,vmax=80,aspect='auto')
diff=matrix[:,1:]-matrix[:,[0]]
im2=axs[1].imshow(diff,cmap='RdBu',vmin=-8,vmax=8,aspect='auto')
for ax in axs:
    ax.spines[:].set_visible(False);ax.tick_params(length=0);ax.set_yticks(np.arange(13),[regnames[n] for n in names])
axs[1].set_yticklabels([])
axs[0].set_xticks(range(4),["Control","Attention","Context","Partial"],rotation=28,ha='right')
axs[1].set_xticks(range(3),["Attention","Context","Partial"],rotation=28,ha='right')
for y in range(13):
    for x in range(4):axs[0].text(x,y,f"{matrix[y,x]:.1f}",ha='center',va='center',fontsize=7,color='white' if matrix[y,x]>53 else '#272727')
    for x in range(3):axs[1].text(x,y,f"{diff[y,x]:+.1f}",ha='center',va='center',fontsize=7,color='white' if abs(diff[y,x])>5.5 else '#272727')
axs[0].set_title("(a) Regional IoU (%)",loc='left');axs[1].set_title("(b) Difference from control (pp)",loc='left')
fig.colorbar(im,ax=axs[0],fraction=.04,pad=.025);fig.colorbar(im2,ax=axs[1],fraction=.045,pad=.025)
fig.tight_layout(pad=.8);save(fig,"regional_performance")

# Validation curves: every retained seed shown; no test-driven smoothing/selection.
fig,axs=plt.subplots(2,2,figsize=(7.16,4.3),sharex=True,sharey=True)
curve_receipts=[]
for ax,name in zip(axs.flat,sel):
    for seed,style in zip((42,123,777),('-', '--', ':')):
        paths=[ROOT / 'results/validation_curves' / name / f'seed_{seed}.csv']
        assert len(paths)==1,(name,seed,paths)
        p=paths[0];df=pd.read_csv(p).dropna(subset=['val/IoU']).groupby('epoch',as_index=False).last()
        ax.plot(df.epoch+1,100*df['val/IoU'],ls=style,lw=1.1,color=COLORS[name],label=f'Seed {seed}')
        ck=next(v for v in manifest['runs'] if v['study']=='full_confirm_20261111' and v['variant']==name and v['seed']==seed)
        ax.scatter(ck['checkpoint_epoch_zero_based']+1,100*ck['best_val_iou'],s=12,color=COLORS[name],zorder=4)
        curve_receipts.append({'source':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'epochs':len(df)})
    ax.set_title(LABELS[name],loc='left');ax.set_ylim(0,53);ax.set_xlim(1,75);ax.set_yticks([0,20,40,50])
axs[0,0].set_ylabel('Validation IoU (%)');axs[1,0].set_ylabel('Validation IoU (%)')
axs[1,0].set_xlabel('Epoch');axs[1,1].set_xlabel('Epoch');axs[0,0].legend(fontsize=7,loc='lower right')
fig.tight_layout(pad=.8);save(fig,'validation_curves')
(EVID/'curve_sources.json').write_text(json.dumps(curve_receipts,indent=2)+'\n')

# Draw the tensor flow directly in matplotlib for vector publication output.
def box(ax,x,y,w,h,text,color='#F2F4F6',edge='#4D4D4D',size=8,ls='-'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.015,rounding_size=.035',facecolor=color,edgecolor=edge,lw=.9,linestyle=ls))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.4)

def arrow(ax,a,b,color='#4D4D4D',style='-',rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,color=color,lw=.9,linestyle=style,connectionstyle=f'arc3,rad={rad}'))

fig,ax=plt.subplots(figsize=(7.16,3.75));ax.axis('off');ax.set_xlim(-.1,10.6);ax.set_ylim(-.25,5.35)
box(ax,.1,4.35,1.5,.65,'15 dates × 11 ch.\n128 × 128 pixels',size=6.3)
enc=[(2,4.35,'E0: 64 × 128²'),(2,3.3,'E1: 64 × 64²'),(2,2.25,'E2: 64 × 32²'),(2,1.2,'E3: 128 × 16²')]
for x,y,label in enc:box(ax,x,y,1.65,.65,label+'\n15 dates',color='#DDF3DE',size=6.5)
arrow(ax,(1.6,4.67),(2,4.67))
for i in range(3):arrow(ax,(2.82,enc[i][1]),(2.82,enc[i+1][1]+.65))
box(ax,4.2,1.05,1.8,.95,'L-TAE over time\n16 query heads\nDates → one map',color='#D9E6F4',size=6.5)
arrow(ax,(3.65,1.52),(4.2,1.52))
box(ax,6.55,1.05,1.85,.95,'Spatial attention\n4 heads, 256 tokens\n128 channels',color='#D9E6F4',edge=BLUE,size=6.5)
arrow(ax,(6,1.52),(6.55,1.52))
decs=[(6.55,2.25,'D32: 64 × 32²'),(6.55,3.3,'D64: 32 × 64²'),(6.55,4.35,'D128: 32 × 128²')]
for x,y,label in decs:box(ax,x,y,1.85,.65,label+'\nUpsample + skip',size=6.5)
arrow(ax,(7.48,2.0),(7.48,2.25))
for i in range(2):arrow(ax,(7.48,decs[i][1]+.65),(7.48,decs[i+1][1]))
for (x,y,label),(xx,yy,ll) in zip(enc[:3],decs[::-1]):
    arrow(ax,(3.65,y+.325),(6.55,yy+.325),color=GREEN)
    ax.text(5.05,y+.43,'Temporal mask aggregation',ha='center',fontsize=6.9,color='#27666D')
arrow(ax,(5.05,2.0),(5.05,2.25),color=MID,style='--')
ax.text(5.1,2.05,'Masks',ha='left',fontsize=7,color=BLUE)
box(ax,8.95,4.35,1.4,.65,'Logits + sigmoid\n1 × 128 × 128',size=6.2)
arrow(ax,(8.4,4.675),(8.95,4.675))
ax.text(.15,.2,'Encoder weights are shared over all dates. The spatial attention block acts after temporal pooling.',fontsize=8)
save(fig,'selected_architecture')

fig,ax=plt.subplots(figsize=(7.16,2.75));ax.axis('off');ax.set_xlim(0,10);ax.set_ylim(0,3.7)
stages=[(.1,'S2 + DEM\n15 dates',1.1,'#F2F4F6'),(1.7,'Partial spatial\nencoder',1.9,'#DDF3DE'),(4.1,'L-TAE temporal\npooling',1.5,'#D9E6F4'),(6.1,'Spatial attention\nbefore decoder',1.7,'#D9E6F4'),(8.3,'U-Net decoder\n+ output mask',1.55,'#F2F4F6')]
for x,label,w,c in stages:box(ax,x,1.6,w,.9,label,color=c,edge=BLUE if x==6.1 else '#4D4D4D',size=6.5,ls='--')
for i in range(4):arrow(ax,(stages[i][0]+stages[i][2],2.05),(stages[i+1][0],2.05),style='--')
arrow(ax,(2.65,2.5),(9,2.5),color=GREEN,style='--',rad=-.22)
ax.text(5.9,3.45,'Attention-weighted encoder skips',ha='center',fontsize=8,color='#27666D')
ax.text(2.65,1.12,'From early_partial\nLower early spatial arithmetic',ha='center',fontsize=8)
ax.text(6.95,1.12,'From context_attention\nContent-dependent spatial context',ha='center',fontsize=8)
ax.text(5,.18,'Proposed combination: untrained; no measured IoU or latency is claimed.',ha='center',fontsize=8,color=RED)
save(fig,'future_hybrid')

# Fixed, reproducible qualitative examples: first manifest patch in three inventories.
visual=ROOT/'results/qualitative_examples'
selection=json.loads((visual/'selection.json').read_text())
qrows=[]
fig,axs=plt.subplots(3,6,figsize=(7.16,4.35))
for row,choice in enumerate(selection):
    p=visual/(choice['patch_id']+'.json')
    packet=json.loads(p.read_text())
    index=packet['patch_index']
    entry=[packet['patch_id'],packet['inventory'],packet['dates'],packet['confusion_counts']]
    inventory=packet['inventory']
    args=[index,packet['rgb_jpeg_base64'],packet['probability_png_base64']]
    rgb=np.array(Image.open(io.BytesIO(base64.b64decode(args[1]))))
    encoded=np.array(Image.open(io.BytesIO(base64.b64decode(args[2]))))
    if encoded.ndim==3:encoded=encoded[:,:,0]
    target=encoded[:128,:]>0
    # Eighth chronologically sorted observation, fixed independently of scores.
    rgb=rgb[128:256,256:384,:]
    axs[row,0].imshow(rgb);axs[row,1].imshow(target,cmap='gray',vmin=0,vmax=1)
    for model in range(4):
        pred=encoded[(1+model)*128:(2+model)*128,:]>=128
        tp=int((pred & target).sum());fp=int((pred & ~target).sum());fn=int((~pred & target).sum())
        assert [tp,fp,fn]==entry[3][0][model],(entry[0],model,[tp,fp,fn],entry[3][0][model])
        error=np.ones((128,128,3))*.95
        error[pred&target]=[.06,.30,.57]
        error[pred&~target]=[.71,.26,.26]
        error[~pred&target]=[.96,.68,.24]
        axs[row,model+2].imshow(error)
        axs[row,model+2].set_xlabel(f'IoU {100*tp/(tp+fp+fn):.1f}%',fontsize=7,labelpad=2)
    axs[row,0].set_ylabel(entry[0].replace('_','\n',1),fontsize=7)
    qrows.append({'patch_index':index,'patch_id':entry[0],'inventory':inventory,'seed':42,'frame_one_based':8,'date':entry[2][7],'asset_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
for ax,title in zip(axs[0],['RGB (date 8)','Reference','Control','Attention','Context 3 × 3','Partial encoder']):ax.set_title(title,fontsize=8,pad=4)
for ax in axs.flat:
    ax.set_xticks([]);ax.set_yticks([]);ax.spines[:].set_visible(False)
fig.legend(handles=[Patch(color=BLUE,label='True positive'),Patch(color=RED,label='False positive'),Patch(color='#F5AD3D',label='False negative')],loc='lower center',ncol=3,fontsize=7,bbox_to_anchor=(.5,-.005))
fig.tight_layout(pad=.3,rect=(0,.05,1,1));save(fig,'qualitative_examples')
(EVID/'qualitative_selection.json').write_text(json.dumps(qrows,indent=2)+'\n')

# Derived quantities: descriptive estimates only, never substituted for runs.
ctrl=indexed.loc['control'];att=indexed.loc['context_attention'];part=indexed.loc['early_partial']
derived={
    'original_new_variants':25,'original_models_including_control':26,
    'supplemental_stabilized_configurations':2,'all_configurations_including_control':28,
    'completed_three_seed_configurations':27,'successful_checkpoint_evaluations':83,
    'planned_original_plus_stabilized_runs':84,'retained_numerical_failures':1,
    'partial_flop_reduction_percent':100*(1-part.counted_forward_GFLOPs/ctrl.counted_forward_GFLOPs),
    'partial_latency_reduction_percent':100*(1-part.synthetic_mean_batch_ms/ctrl.synthetic_mean_batch_ms),
    'attention_parameter_increment':int(att.parameters-ctrl.parameters),
    'attention_flop_increment':att.counted_forward_GFLOPs-ctrl.counted_forward_GFLOPs,
    'hybrid_analytic_parameters':int(part.parameters+att.parameters-ctrl.parameters),
    'hybrid_analytic_counted_GFLOPs':part.counted_forward_GFLOPs+att.counted_forward_GFLOPs-ctrl.counted_forward_GFLOPs,
    'hybrid_status':'Proposed, untrained; analytic counts assume unchanged bottleneck dimensions and exactly composed modules.'
}
(EVID/'derived_quantities.json').write_text(json.dumps(derived,indent=2)+'\n')
print(json.dumps(derived,indent=2))
print(f'Wrote {len(list(FIG.glob("*.pdf")))} publication figures and {len(list(TAB.glob("*.tex")))} numeric tables.')
