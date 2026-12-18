"""Diagnostic reconstructions of selected supplemental panels, independent of the reference images."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[2]
out=root/'outputs'
def save(fig,name):
    fig.tight_layout()
    fig.savefig(out/(name+'.png'),dpi=160)
    plt.close(fig)

task=pd.read_csv(root/'data/experiment_1/comparison.csv')
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,k in zip(axes,['accuracy','dprime']):
    g=task.groupby('Experiment')[k]
    ax.bar(range(1,5),g.mean(),yerr=g.sem(),capsize=3)
    ax.set(xlabel='Properties',ylabel=k)
save(fig,'S1_condition_checks')

acc=pd.read_csv(root/'data/experiment_2/accuracy.csv')
atm=pd.read_csv(root/'data/experiment_2/trials.csv')
fig,axes=plt.subplots(1,2,figsize=(11,5))
alloc=pd.crosstab([acc.participant,acc.Experiment],acc.PostattQ_resp,normalize='index')*100
g=alloc.groupby(level=1)
g.mean().plot.bar(ax=axes[0],yerr=g.std(),rot=0,ylabel='Comparison trials (%) +/- SD')
accuracy=acc.groupby(['participant','Experiment','Validity']).corr_num.mean().unstack()*100
g=accuracy.groupby(level=1)
g.mean().plot.bar(ax=axes[1],yerr=g.sem(),rot=0,ylabel='Accuracy (%) +/- SEM')
axes[1].axhline(50,ls='--',color='gray')
save(fig,'S2_checks')

fig,axes=plt.subplots(2,2,figsize=(10,7))
for col,factor in enumerate(['Experiment','Validity']):
    cells=pd.read_csv(out/('ATM_'+factor+'.csv'))
    for row,key in enumerate(['repulsion_proportion','error_sd']):
        ax=axes[row,col]
        for label,group in cells.groupby(factor):
            g=group.groupby('signed_angle')[key]
            ax.errorbar(g.mean().index,g.mean(),yerr=g.sem(),label=label,marker='o')
        ax.legend()
        ax.set(xlabel='Signed separation (degrees)',ylabel=key+' +/- SEM')
save(fig,'S3_checks')

p=pd.read_csv(out/'combined_precision_sides.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,factor in zip(axes,['side','Dataset']):
    p['angle']=p['abs'] if factor=='side' else p['abs']*p.side.map({'negative':-1,'positive':1})
    for label,group in p.groupby(factor):
        g=group.groupby('angle').error_sd
        ax.errorbar(g.mean().index,g.mean(),yerr=g.sem(),label=label,marker='o')
    ax.legend()
    ax.set(xlabel=('Absolute' if factor=='side' else 'Signed')+' separation (degrees)',ylabel='Error SD (degrees) +/- SEM')
save(fig,'S4_precision_checks')

# S3C, mean signed errors within each participant cell before group SEM.
fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
for row,subset in enumerate(['cued','multiple']):
    cells=pd.read_csv(out/f'ATM_property_{subset}.csv')
    for ax,(category,frame) in zip(axes[row],cells.groupby('Category')):
        for validity,group in frame.groupby('Validity'):
            g=group.groupby('signed_angle').corrected_error_distance
            ax.errorbar(g.mean().index,g.mean(),yerr=g.sem(),label=validity,marker='o')
        ax.set(title=subset+' / '+category,xlabel='Signed separation (degrees)',ylabel='MED (degrees) +/- SEM')
        ax.legend()
save(fig,'S3C_checks')
