"""Facility X: deterministic expected-value simulation; no empirical inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'; F=ROOT/'figures'; D.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
fac=['Fitness suite','Activity studios','Racquet courts','Aquatics','Performance hall']
blocks=['Morning','Daytime','Evening']; cohorts=['Students','Staff','Community','Performance']
pillars=['Student access','Staff wellbeing','Community access','Performance','Financial resilience','Digital readiness']
cap=np.array([[160,160,160],[80,80,80],[48,48,48],[100,100,100],[60,60,60]],float)
demand=np.array([[105,90,230],[40,47,115],[19,30,42],[55,38,115],[45,48,68]],float)
shares=np.array([[.60,.15,.20,.05],[.50,.20,.25,.05],[.25,.15,.55,.05],[.30,.20,.45,.05],[.15,.10,.10,.65]])
q=np.array([.90,.88,.85,.92]); price=np.array([5,7,18,6,9.]);
# Scores are illustrative expert-judgement inputs, not observed outcomes.
scores=np.array([[.90,.65,.55,.45,.75,.70],[.80,.80,.75,.45,.60,.65],[.40,.45,.40,.30,.85,.50],[.65,.70,.90,.40,.55,.65],[.55,.40,.30,.95,.60,.55]])
w=np.array([.25,.15,.20,.10,.20,.10]); A=w[:,None]/w[None,:]
vals,vecs=np.linalg.eig(A); i=vals.real.argmax(); ahp=abs(vecs[:,i].real); ahp/=ahp.sum(); cr=(vals[i].real-6)/5/1.24
assert np.allclose(ahp,w) and abs(cr)<1e-10
req=demand[:,:,None]*shares[:,None,:]
# Booked requests served pro rata within each block; expected attendance is conditional on bookings.
base=req*np.minimum(1,cap/demand)[:,:,None]
# Greedy redirection of otherwise unserved demand; requests and bookings remain conserved.
# All alternatives are hypothetical compatible offers; take-up applies to unmatched requests.
routes=[(0,2,0,1),(0,2,0,0),(1,2,1,1),(1,2,1,0),(3,2,3,1),(3,2,3,0),(4,2,4,1),(0,2,1,1)]
def simulate(mult=1.,accept=.60):
    r=req*mult; ratio=np.divide(cap,demand*mult,out=np.ones_like(cap),where=demand*mult>0); b=r*np.minimum(1,ratio)[:,:,None]; out=b.copy(); unmet=r-b
    budget=unmet.copy()*accept
    moved=[]
    for f,t,g,s in routes:
        eligible=budget[f,t].copy(); spare=max(0.,cap[g,s]-out[g,s].sum())
        amount=min(eligible.sum(),spare)
        if amount>1e-10:
            delta=eligible*amount/eligible.sum(); out[g,s]+=delta; budget[f,t]-=delta
            moved.append((fac[f],blocks[t],fac[g],blocks[s],amount))
    den=r.sum(axis=(0,1)); before=b.sum(axis=(0,1))/den; after=out.sum(axis=(0,1))/den
    # Explicit guardrails: no group loses access; max-min gap cannot increase by more than 0.02.
    gap=lambda x:x.max()-x.min()
    if (after<before-1e-9).any() or gap(after)>gap(before)+.02+1e-9:
        out=b.copy(); moved=[]
    assert (out.sum(axis=2)<=cap+1e-8).all()
    assert out.sum()<=r.sum()+1e-8
    assert (out>=b-1e-8).all()
    assert (out.sum(axis=(0,1))<=r.sum(axis=(0,1))+1e-8).all()
    assert (out.sum(axis=(0,1))/den>=before-1e-9).all()
    assert gap(out.sum(axis=(0,1))/den)<=gap(before)+.02+1e-9
    if accept==0: assert np.allclose(out,b)
    return r,b,out,moved
r,b,o,m=simulate()
def metrics(x,r):
    att=(x*q).sum(axis=2); revenue=(att*price[:,None]).sum(axis=1)
    return dict(bookings=x.sum(),attended=att.sum(),unmet=r.sum()-x.sum(),occupancy=att.sum()/cap.sum(),revenue=revenue.sum(),rpah=revenue.sum()/60,gap=np.ptp(x.sum(axis=(0,1))/r.sum(axis=(0,1))))
rows=[]
for f in range(5):
    for t in range(3):
        for g in range(4):
            rows.append([fac[f],blocks[t],cohorts[g],cap[f,t],4,req[f,t,g],b[f,t,g],o[f,t,g],q[g],price[f]])
pd.DataFrame(rows,columns=['facility','block','cohort','block_capacity_shared','block_hours_shared','requests','baseline_bookings','scenario_bookings','attendance_probability','yield_per_attendance']).to_csv(D/'synthetic_blocks.csv',index=False)
att=(b*q).sum(axis=2); u=att.sum(axis=1)/cap.sum(axis=1); rpah=(att*price[:,None]).sum(axis=1)/12; s=scores@ahp; norm=np.minimum(rpah/150,1); value=.50*s+.25*u+.25*norm
summary=pd.DataFrame({'facility':fac,'utilisation':u,'rpah':rpah,'strategic_score':s,'value':value}); summary.to_csv(D/'facility_scores.csv',index=False)
pd.DataFrame(scores,columns=pillars,index=fac).to_csv(D/'pillar_scores.csv'); pd.DataFrame(A,index=pillars,columns=pillars).to_csv(D/'ahp_matrix.csv')
pd.DataFrame(m,columns=['origin','origin_block','destination','destination_block','redirected']).to_csv(D/'redirected.csv',index=False)
pd.DataFrame([metrics(b,r),metrics(o,r)],index=['Baseline','STRIVE']).to_csv(D/'scenario_summary.csv')
co=pd.DataFrame({'cohort':cohorts,'baseline':b.sum(axis=(0,1))/r.sum(axis=(0,1)),'scenario':o.sum(axis=(0,1))/r.sum(axis=(0,1))}); co.to_csv(D/'cohort_access.csv',index=False)
sens=[]
for mult in [.8,1,1.2]:
    for a in [0,.3,.6,.9]:
        rr,bb,oo,_=simulate(mult,a); sens.append({'demand_multiplier':mult,'acceptance':a,**metrics(oo,rr),'baseline_unmet':metrics(bb,rr)['unmet']})
sens=pd.DataFrame(sens);sens.to_csv(D/'sensitivity.csv',index=False)
ws=[]
for fw in [.1,.2,.4,.6]:
    v=w.copy(); v[np.arange(6)!=4]*=(1-fw)/.8; v[4]=fw
    ss=scores@v; vv=.5*ss+.25*u+.25*norm
    for f,x,y in zip(fac,ss,vv): ws.append([fw,f,x,y])
pd.DataFrame(ws,columns=['financial_weight','facility','strategic','value']).to_csv(D/'weight_sensitivity.csv',index=False)
# GOAL-ALIGN: illustrative expected retention from a prespecified logistic response, not fitted.
from math import exp
logit=lambda x:1/(1+exp(-x))
ret=[]
for goal,n,fit0,fit1 in [('Skill mastery',120,.45,.80),('Social connection',90,.40,.75),('Health maintenance',150,.55,.85),('External incentive',100,.35,.65)]:
    for beta in [0,.4,.8]:
        p0=logit(.35+beta*fit0); p1=logit(.35+beta*fit1)
        ret.append([goal,n,fit0,fit1,beta,p0,p1,n*(p1-p0)])
ret=pd.DataFrame(ret,columns=['goal','cohort_size','baseline_fit','aligned_fit','beta','baseline_probability','aligned_probability','incremental_expected_retained']);ret.to_csv(D/'retention.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained'); im=ax.imshow(att/cap,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(3),blocks);ax.set_yticks(range(5),fac);fig.colorbar(im,ax=ax,label='Attended utilisation');
for i in range(5):
    for j in range(3): ax.text(j,i,f'{att[i,j]/cap[i,j]:.0%}',ha='center',va='center',color='white' if att[i,j]/cap[i,j]>.65 else 'black')
fig.savefig(F/'heatmap.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained');ax.scatter(rpah,s,c='#176b87',s=60); ax.axvline(110,color='grey',ls='--');ax.axhline(.60,color='grey',ls='--');
for x,y,n in zip(rpah,s,fac): ax.annotate(n,(x,y),xytext=(5,5),textcoords='offset points',fontsize=9)
ax.set(xlabel='RPAH (synthetic units per hour)',ylabel='Strategic score',xlim=(0,max(rpah)*1.45),ylim=(.25,.95));fig.savefig(F/'quadrants.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,3.7),layout='constrained');xx=np.arange(4);ax.bar(xx-.18,co.baseline,.36,label='Baseline',color='#9eb6c1');ax.bar(xx+.18,co.scenario,.36,label='STRIVE',color='#176b87');ax.set_xticks(xx,cohorts);ax.set_ylim(0,1.05);ax.set_ylabel('Share of requests booked');ax.legend();fig.savefig(F/'equity.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,3.7),layout='constrained');
for mult,z in sens.groupby('demand_multiplier'): ax.plot(z.acceptance,z.unmet,marker='o',label=f'Demand × {mult:g}')
ax.set(xlabel='Acceptance of alternative offer',ylabel='Unserved requests per day');ax.legend();fig.savefig(F/'sensitivity.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.5,3.7),layout='constrained');z=ret[ret.beta==.8];xx=np.arange(4);ax.bar(xx-.18,z.baseline_probability,.36,label='Baseline',color='#9eb6c1');ax.bar(xx+.18,z.aligned_probability,.36,label='Aligned',color='#176b87');ax.set_xticks(xx,['Skill','Social','Health','External']);ax.set_ylim(0,1);ax.set_ylabel('Assumed 90-day retention probability');ax.legend();fig.savefig(F/'retention.pdf');plt.close(fig)
print('CR',cr);print(summary.to_string(index=False));print(pd.DataFrame([metrics(b,r),metrics(o,r)]).to_string());print(co.to_string(index=False));print(sens.to_string(index=False));print(ret.groupby('beta').incremental_expected_retained.sum());print(pd.DataFrame(m))

# Independent baseline waitlist experiment. A fraction of expected non-attendance
# is assumed to become advance cancellations; replacements are drawn only from
# originally unserved requests in the same block. No STRIVE effects are added.
waitlist=[]
base_m=metrics(b,r)
for release in [0.,.25,.50,.75,1.]:
    released=b*(1-q)*release
    eligible=(r-b)*.70
    take=np.minimum(released.sum(axis=2),eligible.sum(axis=2))
    replacements=np.divide(eligible,eligible.sum(axis=2,keepdims=True),out=np.zeros_like(eligible),where=eligible.sum(axis=2,keepdims=True)>0)*take[:,:,None]
    active=b-released+replacements
    attendance=b*q+replacements*q # released reservations were non-attenders by construction
    assert (active.sum(axis=2)<=cap+1e-8).all()
    assert (replacements<=r-b+1e-8).all()
    assert (attendance.sum(axis=2)<=cap+1e-8).all()
    assert (attendance<=active+1e-8).all()
    rev=(attendance.sum(axis=2)*price[:,None]).sum()
    waitlist.append(dict(release_fraction=release,offer_acceptance=.70,released=released.sum(),replacement_bookings=replacements.sum(),additional_attendance=(replacements*q).sum(),expected_attendance=attendance.sum(),utilisation=attendance.sum()/cap.sum(),gross_revenue=rev,incremental_revenue=rev-base_m['revenue']))
wl=pd.DataFrame(waitlist);wl.to_csv(D/'waitlist_sensitivity.csv',index=False)
fig,ax=plt.subplots(figsize=(7.2,4),layout='constrained');ax.plot(wl.release_fraction,wl.additional_attendance,marker='o',color='#176b87');ax.set(xlabel='Share of non-attendance released in advance',ylabel='Additional expected attended visits');ax.set_xticks(wl.release_fraction,[f'{z:.0%}' for z in wl.release_fraction]); ax.grid(axis='y',alpha=.2);fig.savefig(F/'waitlist.pdf');plt.close(fig)
# Maximum tolerable discount applied only to incremental STRIVE visits,
# with no substitution or incremental operating costs; cost cases are explicit.
extra_att=(o*q-b*q).sum(); extra_rev=metrics(o,r)['revenue']-base_m['revenue']
fin=[]
for cost in [0,1,2,4,6]:
    for discount in [0,.10,.20,.30]:
        fin.append(dict(cost_per_extra_visit=cost,discount=discount,extra_attendance=extra_att,gross_increment=extra_rev*(1-discount),net_increment=extra_rev*(1-discount)-cost*extra_att))
pd.DataFrame(fin).to_csv(D/'incremental_finance.csv',index=False)
print('\nWaitlist experiment:\n',wl.to_string(index=False)); print('Break-even marginal cost, no discount:',extra_rev/extra_att)
