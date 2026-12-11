from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#182E43','axes.edgecolor':'#64778A','text.color':'#152B40','axes.linewidth':.65,'xtick.color':'#33465B','ytick.color':'#33465B','legend.frameon':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
blue='#145da0';orange='#ae4a08';teal='#007960';purple='#74418b'
def load(n):return pd.read_csv(n+'.csv').query("protocol=='forward_new_module'")
def save(fig,ax,n):
 ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
 fig.savefig(n+'.png',dpi=420,facecolor='white');fig.savefig(n+'.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(4.25,3.1));fig.subplots_adjust(left=.155,right=.965,top=.965,bottom=.18)
t=load('risk_bins')
v=t[t.model.isin(['platt','lightgbm','isotonic'])]
lim=100*max(v.observed_rate.max(),v.mean_risk.max())*1.07
ax.plot([0,lim],[0,lim],color='#89909d',lw=1,ls='--',label='Ideal')
for k,l,c,m in [('lightgbm','Raw LightGBM',blue,'o'),('platt','Platt',orange,'s'),('isotonic','Isotonic',teal,'^')]:
 g=t[t.model==k]
 ax.plot(100*g.mean_risk,100*g.observed_rate,marker=m,color=c,lw=1.2,ms=4,label=l,markeredgewidth=.5,markeredgecolor='white')
ax.set(xlabel='Mean predicted probability (%)',ylabel='Observed withdrawal rate (%)',xlim=(-.06,lim),ylim=(-.06,lim))
ax.legend(loc='upper left',fontsize=8,handlelength=1.6);save(fig,ax,'reliability')
fig,ax=plt.subplots(figsize=(4.25,3.1));fig.subplots_adjust(left=.155,right=.965,top=.965,bottom=.18)
t=load('pr_steps')
for k,l,c,ls in [('lightgbm','LightGBM',blue,'-'),('reduced','Logistic (13)',orange,'--'),('logistic','Logistic (19)',teal,'-.'),('recency','Recency',purple,':')]:
 g=t[t.model==k].groupby('recall_pct').precision.mean()
 ax.step(g.index,g*100,where='pre',lw=1.5,color=c,ls=ls,label=l)
ax.axhline(100*t.prevalence.mean(),ls=(0,(4,3)),lw=1,color='#737d88',label='Mean prevalence')
ax.set(xlabel='Recall (%)',ylabel='Macro precision (%)',xlim=(0,100),ylim=(0,None))
ax.legend(fontsize=7.6,loc='upper right');save(fig,ax,'precision_recall')
fig,ax=plt.subplots(figsize=(4.25,3.05));fig.subplots_adjust(left=.18,right=.96,top=.96,bottom=.19)
t=load('capacity').query("model=='lightgbm' and metric=='mean_cases' and budget==20")
found=t.estimate.iloc[0]*13
pd.DataFrame([dict(minutes=m,effect=e,review_hours=3067*m/60,assumed_cost=3067*m/60*30,break_even=3067*m/60*30/(found*e)) for m in [5,10,15] for e in [.05,.1,.15,.2]]).to_csv('cost_scenarios.csv',index=False)
for m,c,b in [(15,orange,'^'),(10,blue,'o'),(5,teal,'s')]:
 e=np.arange(5,21);ax.plot(e,3067*m/60*30/(found*e/100),color=c,marker=b,markevery=5,lw=1.3,ms=4,label=f'{m} min per review')
ax.set(xlabel='Assumed share of flagged withdrawals prevented (%)',ylabel='Break-even value per case',ylim=(0,7000),xticks=[5,10,15,20]);ax.legend(fontsize=7.7)
save(fig,ax,'cost_sensitivity')

