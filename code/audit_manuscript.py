"""Compare every printed numerical table with regenerated data, at display precision."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data'
text=(ROOT/'main.tex').read_text()
def read(name): return pd.read_csv(D/(name+'.csv'),keep_default_na=False)
def rows(label):
    section=text.split(r'\label{tab:'+label+'}',1)[1].split(r'\bottomrule',1)[0].split(r'\midrule',1)[1]
    return [[c.strip().replace('$','') for c in row.split('&')] for row in section.split(r'\\') if '&' in row and not row.startswith(r'\midrule')]
def numeric_rows(label):
    section=text.split(r'\label{tab:'+label+'}',1)[1].split(r'\bottomrule',1)[0].split(r'\midrule',1)[1].replace(r'\midrule','')
    return [[c.strip().replace('$','') for c in row.split('&')] for row in section.split(r'\\') if '&' in row]
def check(label, expected):
    actual=numeric_rows(label); assert len(actual)==len(expected),(label,len(actual),len(expected))
    for a,b in zip(actual,expected):
        assert len(a)==len(b)+1,(label,a,b)
        for shown,val in zip(a[1:],b):
            if val is None: assert shown=='--'; continue
            clean=shown.replace(',',''); num=float(clean); decimals=len(clean.split('.')[1]) if '.' in clean else 0
            assert abs(num-val)<=.5*10**(-decimals)+1e-9,(label,a[0],shown,val)
    print('PASS table',label, 'all numerical cells')
s=read('synthetic_blocks'); names=list(s.facility.unique()); blocks=['Morning','Daytime','Evening'];
inputs=[]; shares=[]
for n in names:
    ss=s[s.facility==n]; gb=ss.groupby('block'); q=[gb.get_group(b).requests.sum() for b in blocks]; cap=ss.block_capacity_shared.iloc[0]; inputs.append([cap,*q,ss.yield_per_attendance.iloc[0],cap*3]); shares.append(list(gb.get_group('Morning').requests/q[0]))
check('inputs',inputs+[[sum(x[0] for x in inputs),*[sum(x[j] for x in inputs) for j in (1,2,3)],None,sum(x[-1] for x in inputs)]])
check('shares',shares)
check('scores',read('pillar_scores').iloc[:,1:].to_numpy())
f=read('facility_scores'); check('values',np.column_stack([f.utilisation*100,f.rpah,f.strategic_score,f.value]))
a=read('scenario_summary'); check('central',[[s.requests.sum()]*2,*[a[k].to_numpy()*(100 if k in ('occupancy','gap') else 1) for k in ['bookings','attended','unmet','occupancy','revenue','rpah','gap']]])
p=read('stochastic_policies').set_index('policy'); check('policy',p.loc[['Fitness suite + Activity studios','Fitness suite + Aquatics','Fitness suite + Performance hall','Fitness suite','Activity studios','None'],['fixed_cost','expected_net','worst_net']].to_numpy())
p=read('planning_sensitivity').pivot(index='budget',columns='marginal_cost',values='expected_net'); check('cost',p.to_numpy())
r=read('retention').query('beta == .8'); check('ret',r[['cohort_size','baseline_fit','aligned_fit','baseline_probability','aligned_probability']].to_numpy())
# Abstract vs central and selected policy results.
abstract=text.split(r'\section*{Abstract}',1)[1].split(r'\textbf{Keywords:',1)[0]
for val in ['959','1,087','128','51.2',f'{a.occupancy.iloc[0]*100:.2f}',f'{a.occupancy.iloc[1]*100:.2f}',f'{a.gap.iloc[0]*100:.2f}',f'{a.gap.iloc[1]*100:.2f}']:
    assert val in abstract,val
info=read('information_value').iloc[0]; pol=read('stochastic_policies').iloc[0]
assert f'{info.expected_optimum:.2f}' in abstract and f'{pol.probability_loss*100:.2f}' in abstract
print('PASS abstract: central counts, utilisation, access gap, optimum, loss probability')
# Check all referenced labels and bibliography keys exist.
labels=set(re.findall(r'\\label\{([^}]+)\}',text)); refs=set(re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text)); labels.update(re.findall(r'\\fig\{[^}]+\}\{[^}]+\}\{([^}]+)\}',text)); assert refs<=labels,refs-labels
keys=set(re.findall(r'\\bibitem(?:\[[^]]*\])?\{([^}]+)\}',text)); cites={k.strip() for group in re.findall(r'\\cite[pt]?\{([^}]+)\}',text) for k in group.split(',')}; assert cites<=keys,cites-keys
for file in ['heatmap','quadrants','sensitivity','policy_risk']:
    assert (ROOT/'figures'/(file+'.pdf')).stat().st_size>1000
print('PASS source cross-references and bibliography keys; all four article figure files present')

# Robustness table and text against the exported summary.
rs=read('robustness_summary').iloc[0]; ro=read('robustness_route_order').iloc[0]
for s in [f'{int(ro.orders_tested):,}',f'{ro.min_unserved:.1f}',f'{ro.max_unserved:.1f}',f'{rs.mean_contribution_ratio_greedy_to_lp:.5f}',f'{rs.min_contribution_ratio_greedy_to_lp:.4f}',f'{100*rs.share_vss_positive:.1f}',f'{rs.mean_vss:.2f}',f'{rs.max_vss:.2f}',f'{rs.mean_evpi:.2f}',f'{rs.max_evpi:.2f}']:
    assert s in text,s
print('PASS robustness table and text against robustness_summary.csv')

# Selected prose numbers (central incremental finance and information value).
sm=read('scenario_summary'); extra_rev=sm.revenue.iloc[1]-sm.revenue.iloc[0]; extra_att=sm.attended.iloc[1]-sm.attended.iloc[0]
inf=read('information_value').iloc[0]; fin=read('incremental_finance'); net=fin[(fin.cost_per_extra_visit==2)]
for s in [f'{extra_rev:.2f}',f'{extra_att:.2f}',f'{extra_rev/extra_att:.2f}',f'{net[net.discount==0].net_increment.iloc[0]:.2f}',f'{net[net.discount==.2].net_increment.iloc[0]:.2f}',f'{inf.expected_perfect_information:.2f}',f'{inf.EVPI:.2f}',f'{inf.EV_objective:.2f}',f'{inf.EEV:.2f}']:
    assert s in text,s
print('PASS selected prose numbers (Section 5.2-5.3) against CSV outputs')
