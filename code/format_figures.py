"""Create publication-size vector figures from the generated CSV results."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data'; F=ROOT/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.dpi':160})
fac=['Fitness suite','Activity studios','Racquet courts','Aquatics','Performance hall']; short=['Fitness','Studios','Racquet','Aquatics','Performance']; blocks=['Morning','Daytime','Evening']
b=pd.read_csv(D/'synthetic_blocks.csv'); b['attendance']=b.baseline_bookings*b.attendance_probability
z=b.groupby(['facility','block']).agg(att=('attendance','sum'),cap=('block_capacity_shared','first')); z['u']=z.att/z.cap
m=z.u.unstack().reindex(index=fac,columns=blocks).values
fig,ax=plt.subplots(figsize=(3.25,2.05),layout='constrained'); im=ax.imshow(m,vmin=0,vmax=1,cmap='Blues',aspect='auto');ax.set_xticks(range(3),blocks);ax.set_yticks(range(5),short);ax.tick_params(length=0)
for i in range(5):
    for j in range(3):ax.text(j,i,f'{m[i,j]:.0%}',ha='center',va='center',color='white' if m[i,j]>.65 else '#111111',fontsize=9)
c=fig.colorbar(im,ax=ax,fraction=.055,pad=.035,ticks=[0,.5,1]);c.ax.yaxis.set_major_formatter(PercentFormatter(1));fig.savefig(F/'heatmap.pdf');plt.close(fig)
z=pd.read_csv(D/'facility_scores.csv');fig,ax=plt.subplots(figsize=(3.25,2.35),layout='constrained');ax.scatter(z.rpah,z.strategic_score,c='#23576e',s=24);ax.axvline(110,color='grey',lw=.8,ls='--');ax.axhline(.60,color='grey',lw=.8,ls='--')
for x,y,n,off in zip(z.rpah,z.strategic_score,short,[(-5,7),(5,7),(4,-11),(4,-12),(4,5)]):ax.annotate(n,(x,y),xytext=off,textcoords='offset points',fontsize=7.8,ha='right' if n=='Fitness' else 'left')
ax.set(xlabel='RPAH (units per hour)',ylabel='Strategic score',xlim=(73,148),ylim=(.42,.78));ax.grid(alpha=.12);fig.savefig(F/'quadrants.pdf');plt.close(fig)
z=pd.read_csv(D/'sensitivity.csv');fig,ax=plt.subplots(figsize=(3.25,2.25),layout='constrained');
for (d,v),marker in zip(z.groupby('demand_multiplier'),['o','s','^']):ax.plot(v.acceptance,v.unmet,marker=marker,markersize=4,label=f'{d:.0%} demand',lw=1.4)
ax.set(xlabel='Acceptance of alternative offer',ylabel='Unserved requests/day',xticks=[0,.3,.6,.9]);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.legend(fontsize=7.5,frameon=False);ax.grid(axis='y',alpha=.2);fig.savefig(F/'sensitivity.pdf');plt.close(fig)
z=pd.read_csv(D/'selected_policy.csv');m=z.pivot(index='demand_multiplier',columns='acceptance',values='net');fig,ax=plt.subplots(figsize=(3.25,2.25),layout='constrained');im=ax.imshow(m.values,cmap='RdYlGn',vmin=-max(abs(m.values.flatten())),vmax=max(abs(m.values.flatten())),aspect='auto');ax.set_xticks(range(3),[f'{v:.0%}' for v in m.columns]);ax.set_yticks(range(3),[f'{v:.0%}' for v in m.index]);ax.set(xlabel='Offer acceptance',ylabel='Demand multiplier');ax.tick_params(length=0)
for i in range(3):
    for j in range(3):ax.text(j,i,f'{m.values[i,j]:.0f}',ha='center',va='center',fontsize=9,color='white' if m.values[i,j]>310 else 'black')
fig.colorbar(im,ax=ax,fraction=.055,pad=.035,label='Net units/day');fig.savefig(F/'policy_risk.pdf');plt.close(fig)
