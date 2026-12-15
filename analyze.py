"""Regenerate all figures and LaTeX result tables from recorded experiments."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import METHODS,TASKS,SHIFTS,dataset,corrupt
P=Path(__file__).resolve().parent; O=P/'paper'; R=P/'results'; O.mkdir(exist_ok=True)
m=pd.read_csv(R/'metrics.csv'); runs=pd.read_csv(R/'runs.csv'); ck=pd.read_csv(R/'checkpoints.csv'); curves=pd.read_csv(R/'curves.csv')
assert len(m)==400 and len(runs)==40 and len(curves)==1200 and len(ck)==240
assert not m.duplicated(['task','seed','method','shift']).any() and m[['acc','macro_f1','nll','ece']].notna().all().all()
agg=m[m['shift']!='clean'].groupby(['task','method','seed'])[['acc','macro_f1','nll','ece']].mean().reset_index(); clean=m[m['shift']=='clean']
fmt=lambda a,scale=100: f'{a.mean()*scale:.2f} $\\pm$ {a.std()*scale:.2f}'
labels={'MLP':'MLP','Hat-KAN':'Hat','RBF-KAN':'RBF','LinRBF-KAN':'LinRBF'}
def table(name, cols, header, rows):
    (O/name).write_text('\\begin{tabular}{'+cols+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(map(str,r))+' \\\\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n')
rows=[]; perf=[]; seeds=[]; allrows=[]; timing=[]; cm=[]; summary=[]
for task in TASKS:
    for method in METHODS:
        a=clean[(clean.task==task)&(clean.method==method)]; b=agg[(agg.task==task)&(agg.method==method)]; r=runs[(runs.task==task)&(runs.method==method)]; d=m[(m.task==task)&(m.method==method)]
        rows.append([task,labels[method],int(r.params.iloc[0]),fmt(a.acc),fmt(b.acc),fmt(b.macro_f1),fmt(a.nll,1),fmt(b.nll,1),fmt(a.ece),fmt(b.ece)])
        perf.append([task,labels[method],fmt(r.train_s,1),fmt(r.latency_ms,1),f'{r.best_epoch.mean():.1f}'])
        allrows.append([task,labels[method]]+[f'{d[d["shift"]==s].acc.mean()*100:.2f}' for s in SHIFTS])
        seeds.append([task,labels[method]]+[f'{b[b.seed==s].acc.iloc[0]*100:.2f}' for s in [11,23,37,51,73]])
        q=ck[(ck.task==task)&(ck.method==method)&(ck.train_s<=.2)].sort_values('epoch').groupby('seed').tail(1)
        timing.append([task,labels[method],len(q),f'{q.epoch.mean():.1f}',f'{q.train_s.mean():.3f}',fmt(q.acc)])
        summary.append(dict(task=task,method=method,clean_acc=a.acc.mean(),corrupt_acc=b.acc.mean(),clean_sd=a.acc.std(),corrupt_sd=b.acc.std(),params=r.params.iloc[0],train_s=r.train_s.mean(),latency_ms=r.latency_ms.mean()))
    a=agg[(agg.task==task)&(agg.method=='LinRBF-KAN')].set_index('seed').acc; b=agg[(agg.task==task)&(agg.method=='RBF-KAN')].set_index('seed').acc; delta=100*(a-b); ci=t.ppf(.975,len(delta)-1)*delta.std()/np.sqrt(len(delta)); cm.append([task,f'{delta.mean():+.2f}',f'[{delta.mean()-ci:+.2f}, {delta.mean()+ci:+.2f}]',f'{(delta>0).sum()}/5'])
table('main_table.tex','llrccccccc','Task & Model & Params & Clean acc. & Shift acc. & Shift F1 & Clean NLL & Shift NLL & Clean ECE & Shift ECE',rows)
table('corrupt_table.tex','llrrrrrrrrrr','Task & Model & Clean & N1 & N2 & N3 & C1 & C2 & C3 & T1 & T2 & T3',allrows)
table('cost_table.tex','llrrr','Task & Model & Train (s) & Infer (ms) & Epoch',perf)
table('seed_table.tex','llrrrrr','Task & Model & 11 & 23 & 37 & 51 & 73',seeds)
table('time_table.tex','llrrrr','Task & Model & $n$ & Epoch & Time (s) & Acc. (\\%)',timing)
table('paired_table.tex','lrrr','Task & $\\Delta$ (pp) & 95\\% CI & Wins',cm)
pd.DataFrame(summary).to_csv(R/'summary.csv',index=False)
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Serif','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
colors=['#324e72','#b16a31','#438e83','#8f507d']; markers=['o','s','^','D']
fig,axs=plt.subplots(2,3,figsize=(7.0,3.8),sharex=True)
for i,task in enumerate(TASKS):
    for j,kind in enumerate(['noise','contrast','translate']):
        ax=axs[i,j]; ax.set_title(f'{task}: {kind.title()}',fontsize=9)
        for method,col,mk in zip(METHODS,colors,markers):
            d=m[(m.task==task)&(m.method==method)]; g=d.groupby('shift').acc.agg(['mean','std']).loc[['clean']+[f'{kind}{s}' for s in [1,2,3]]]*100
            ax.errorbar(range(4),g['mean'],yerr=g['std'],marker=mk,ms=3,color=col,lw=1.3,capsize=2,label=labels[method])
        ax.set_ylim(0,105); ax.set_xticks(range(4)); ax.grid(axis='y',alpha=.2)
        if j==0: ax.set_ylabel('Accuracy (%)')
        if i==1: ax.set_xlabel('Severity (0 = clean)')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.025)); fig.tight_layout(rect=[0,0,1,.94]); fig.savefig(O/'robustness.pdf',bbox_inches='tight'); plt.close(fig)
fig,axs=plt.subplots(2,4,figsize=(6.7,2.65))
for i,task in enumerate(TASKS):
    sets,_=dataset(task,11); x,y=sets[2]; ix=np.flatnonzero(y==1)[0]
    for j,s in enumerate(['clean','noise2','contrast2','translate2']):
        ax=axs[i,j]; ax.imshow(corrupt(x,s,11)[ix],cmap='gray',vmin=0,vmax=1,interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
        if i==0: ax.set_title(['Clean','Noise 2','Contrast 2','Translate 2'][j])
        if j==0: ax.set_ylabel(task)
fig.tight_layout(pad=.4); fig.savefig(O/'samples.pdf',bbox_inches='tight'); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(6.7,2.45))
for ax,task in zip(axs,TASKS):
    for method,col in zip(METHODS,colors):
        d=curves[(curves.task==task)&(curves.method==method)].groupby('epoch').val_acc.agg(['mean','std'])*100
        ax.plot(d.index,d['mean'],label=labels[method],color=col); ax.fill_between(d.index,d['mean']-d['std'],d['mean']+d['std'],alpha=.12,color=col)
    ax.set_title(task); ax.set_xlabel('Epoch'); ax.set_ylabel('Validation accuracy (%)'); ax.grid(alpha=.2)
axs[0].legend(loc='lower right',frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(O/'learning.pdf',bbox_inches='tight'); plt.close(fig)
print(pd.DataFrame(summary).to_string(index=False)); print(cm); print(timing)
# Complete condition-level aggregate tables for the supplementary pages.
for task in TASKS:
    rows=[]
    for method in METHODS:
        for shift in SHIFTS:
            a=m[(m.task==task)&(m.method==method)&(m['shift']==shift)]
            rows.append([labels[method],shift,fmt(a.acc),fmt(a.macro_f1),fmt(a.nll,1),fmt(a.ece)])
    table(f'supp_{task.lower()}.tex','llcccc','Model & Condition & Accuracy (\\%) & Macro-F1 (\\%) & NLL (nats) & ECE (\\%)',rows)
