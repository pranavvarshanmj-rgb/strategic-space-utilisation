"""Finite-scenario two-stage planning extension. All inputs are fictional.
Stage 1: choose support packages before scenario revelation. Stage 2: allocate
expected alternative bookings via linear programming. No existing bookings move.
"""
from itertools import product, combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from simulate import fac, blocks, cohorts, cap, demand, req, q, price, scores, w, metrics, simulate
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data'; F=ROOT/'figures'
# Only same-service evening-to-earlier offers in this extension.
services=[0,1,3,4]; fixed=np.array([30.,28.,22.,18.]); marginal=2.; budget=65.
scenarios=[(d,a,p*r) for d,p in [(.8,.25),(1.,.5),(1.2,.25)] for a,r in [(.3,.25),(.6,.5),(.9,.25)]]
assert abs(sum(z[2] for z in scenarios)-1)<1e-12
# Decision variables (facility, destination block, cohort).
arcs=[(f,t,g) for f in services for t in [0,1] for g in range(4)]

def recourse(active,d,a,guard=True,cost=marginal):
    r,base,_,_=simulate(d,0); unmet=r-base; n=len(arcs)
    denom=r.sum(axis=(0,1)); before=base.sum(axis=(0,1))/denom
    A=[]; rhs=[]
    for f in services:
        for g in range(4):
            A.append([float(i==f and k==g) for i,j,k in arcs]);rhs.append(a*unmet[f,2,g])
        for t in [0,1]:
            A.append([float(i==f and j==t) for i,j,k in arcs]);rhs.append(max(0.,cap[f,t]-base[f,t].sum()))
    if guard:
        for g in range(4):
            for h in range(4):
                if g!=h:
                    A.append([(float(k==g)/denom[g]-float(k==h)/denom[h]) for i,j,k in arcs]);rhs.append(np.ptp(before)+.02-before[g]+before[h])
    payoff=np.array([q[g]*(price[f]-cost) for f,t,g in arcs]); bounds=[(0,None) if f in active else (0,0) for f,t,g in arcs]
    sol=linprog(-payoff,A_ub=A,b_ub=rhs,bounds=bounds,method='highs'); assert sol.success,sol.message
    x=base.copy()
    for (f,t,g),v in zip(arcs,sol.x):x[f,t,g]+=v
    rates=x.sum(axis=(0,1))/denom
    assert np.all(x.sum(axis=2)<=cap+1e-7) and np.all(rates>=before-1e-8)
    assert np.all(x.sum(axis=(0,1))<=denom+1e-7)
    for f in services:
        assert np.all(x[f,:2].sum(axis=0)-base[f,:2].sum(axis=0)<=a*unmet[f,2]+1e-7)
    if guard:assert np.ptp(rates)<=np.ptp(before)+.02+1e-8
    m=metrics(x,r); b=metrics(base,r); fee=sum(fixed[services.index(f)] for f in active)
    net=m['revenue']-b['revenue']-cost*(m['attended']-b['attended'])-fee
    assert abs(net-(payoff@sol.x-fee))<1e-7
    return dict(**m,incremental_attendance=m['attended']-b['attended'],incremental_revenue=m['revenue']-b['revenue'],net=net,fixed_cost=fee,baseline_gap=b['gap'],baseline_unmet=b['unmet'])

def policies(B=budget,guard=True,cost=marginal):
    rows=[]; details=[]
    for bits in product([0,1],repeat=4):
        active=tuple(f for f,bit in zip(services,bits) if bit); fee=fixed@bits
        if fee>B:continue
        label=' + '.join(fac[f] for f in active) or 'None'
        results=[]
        for d,a,p in scenarios:
            m=recourse(active,d,a,guard,cost); results.append((p,m));details.append(dict(policy=label,demand_multiplier=d,acceptance=a,probability=p,**m))
        rows.append(dict(policy=label,fixed_cost=fee,expected_net=sum(p*m['net'] for p,m in results),worst_net=min(m['net'] for _,m in results),probability_loss=sum(p for p,m in results if m['net']<-1e-8),expected_unserved=sum(p*m['unmet'] for p,m in results),expected_additional_visits=sum(p*m['incremental_attendance'] for p,m in results)))
    return pd.DataFrame(rows).sort_values('expected_net',ascending=False),pd.DataFrame(details)

p,s=policies(); p.to_csv(D/'stochastic_policies.csv',index=False);s.to_csv(D/'stochastic_scenarios.csv',index=False)
opt=p.iloc[0]; z=s[s.policy==opt.policy].copy(); z.to_csv(D/'selected_policy.csv',index=False)
perfect=sum(t.probability.iloc[0]*t.net.max() for _,t in s.groupby(['demand_multiplier','acceptance']))
assert perfect+1e-8>=opt.expected_net
rows=[]
for B in [0,30,50,65,100]:
    for c in [0,2,4,6]:
        pp,_=policies(B,True,c);rows.append(dict(budget=B,marginal_cost=c,**pp.iloc[0].to_dict()))
pd.DataFrame(rows).to_csv(D/'planning_sensitivity.csv',index=False)
# Full activation benchmark vs original heuristic, separate from budgeted policy.
compare=[]
for d,a in [(1,.6),(1.2,.9)]:
    rr,bb,oo,_=simulate(d,a); hm=metrics(oo,rr)
    for guard in [True,False]:
        lm=recourse(tuple(services),d,a,guard); compare.append(dict(demand_multiplier=d,acceptance=a,guardrail=guard,heuristic_unserved=hm['unmet'],heuristic_revenue=hm['revenue'],heuristic_gap=hm['gap'],**lm))
pd.DataFrame(compare).to_csv(D/'lp_comparison.csv',index=False)
# Prefer an option with lower tail loss via a simple mean/worst objective.
risk=[]
for theta in [0,.25,.5,1.]:
    v=(1-theta)*p.expected_net+theta*p.worst_net; row=p.loc[v.idxmax()];risk.append(dict(risk_weight=theta,objective=v.max(),**row.to_dict()))
pd.DataFrame(risk).to_csv(D/'risk_tradeoff.csv',index=False)
# A matrix chart shows actual calculated net contributions for the chosen plan.
fig,ax=plt.subplots(figsize=(4.0,2.55),layout='constrained'); m=z.pivot(index='demand_multiplier',columns='acceptance',values='net'); im=ax.imshow(m.values,cmap='RdYlGn',vmin=-max(abs(m.values.flatten())),vmax=max(abs(m.values.flatten())),aspect='auto');ax.set_xticks(range(3),[f'{v:.0%}' for v in m.columns]);ax.set_yticks(range(3),[f'{v:.0%}' for v in m.index]);ax.set(xlabel='Offer acceptance',ylabel='Demand multiplier');
for i in range(3):
    for j in range(3):ax.text(j,i,f'{m.values[i,j]:.0f}',ha='center',va='center',fontsize=10)
fig.colorbar(im,ax=ax,label='Net units/day');fig.savefig(F/'policy_risk.pdf');plt.close(fig)
print('\nPOLICIES\n',p.to_string(index=False));print('\nSELECTED\n',z.to_string(index=False));print('Perfect information',perfect,'EVPI',perfect-opt.expected_net);print('\nCOMPARISON\n',pd.DataFrame(compare).to_string(index=False));print('\nRISK\n',pd.DataFrame(risk).to_string(index=False)); print('\nSENSITIVITY\n',pd.DataFrame(rows).to_string(index=False))
pd.DataFrame([dict(expected_perfect_information=perfect,expected_optimum=opt.expected_net,EVPI=perfect-opt.expected_net)]).to_csv(D/'information_value.csv',index=False)

# Expected-value policy: optimise recourse at the probability-weighted mean
# primitive inputs, then evaluate the fixed first-stage policy under all scenarios.
mean_d=sum(d*p for d,a,p in scenarios); mean_a=sum(a*p for d,a,p in scenarios)
ev_rows=[]
for bits in product([0,1],repeat=len(services)):
    if fixed@bits>budget: continue
    active=tuple(f for f,bit in zip(services,bits) if bit)
    label=' + '.join(fac[f] for f in active) or 'None'
    ev_rows.append(dict(policy=label,mean_input_net=recourse(active,mean_d,mean_a)['net']))
ev=pd.DataFrame(ev_rows).sort_values('mean_input_net',ascending=False)
ev.to_csv(D/'mean_input_policies.csv',index=False)
ev_opt=ev.iloc[0]; ev_eval=s[s.policy==ev_opt.policy]
eev=float((ev_eval.probability*ev_eval.net).sum()); vss=float(opt.expected_net-eev)
assert vss>=-1e-8
if abs(vss)<1e-10: vss=0.0
pd.DataFrame([dict(expected_perfect_information=perfect,expected_optimum=opt.expected_net,EVPI=perfect-opt.expected_net,mean_demand=mean_d,mean_acceptance=mean_a,EV_policy=ev_opt.policy,EV_objective=ev_opt.mean_input_net,EEV=eev,VSS=vss)]).to_csv(D/'information_value.csv',index=False)
print('EV policy',ev_opt.policy,'mean-input objective',ev_opt.mean_input_net,'EEV',eev,'VSS',vss)
