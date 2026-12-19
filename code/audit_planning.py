"""Independent aggregation of exported planning results, using sqlite3 and CSV."""
import csv, math, sqlite3
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data'
with (D/'stochastic_scenarios.csv').open() as f: rows=list(csv.DictReader(f))
with (D/'stochastic_policies.csv').open() as f: policies=list(csv.DictReader(f))
con=sqlite3.connect(':memory:')
con.execute('CREATE TABLE scenarios(policy TEXT, demand REAL, acceptance REAL, prob REAL, net REAL, fee REAL, visits REAL, unmet REAL, gap REAL, baseline_gap REAL, revenue_gain REAL)')
con.executemany('INSERT INTO scenarios VALUES (?,?,?,?,?,?,?,?,?,?,?)',[(r['policy'],*[float(r[k]) for k in ['demand_multiplier','acceptance','probability','net','fixed_cost','incremental_attendance','unmet','gap','baseline_gap','incremental_revenue']]) for r in rows])
assert len(policies)==11 and len(rows)==99
assert con.execute('SELECT COUNT(*) FROM scenarios WHERE fee>65 OR gap>baseline_gap+0.02000001 OR ABS(net-(revenue_gain-2*visits-fee))>0.0000001').fetchone()[0]==0
for row in policies:
    actual=con.execute('SELECT SUM(prob),SUM(prob*net),MIN(net),SUM(CASE WHEN net < -0.00000001 THEN prob ELSE 0 END),SUM(prob*unmet),SUM(prob*visits) FROM scenarios WHERE policy=?',(row['policy'],)).fetchone()
    assert math.isclose(actual[0],1,abs_tol=1e-10)
    for value,key in zip(actual[1:],['expected_net','worst_net','probability_loss','expected_unserved','expected_additional_visits']):assert math.isclose(value,float(row[key]),abs_tol=1e-7), (row['policy'],key,value)
    print(row['policy'], 'PASS', actual)
perfect=con.execute('SELECT SUM(prob*best) FROM (SELECT demand,acceptance,prob,MAX(net) AS best FROM scenarios GROUP BY demand,acceptance,prob)').fetchone()[0]
expected=max(float(x['expected_net']) for x in policies)
with (D/'information_value.csv').open() as f: info=next(csv.DictReader(f))
for actual,key in [(perfect,'expected_perfect_information'),(expected,'expected_optimum'),(perfect-expected,'EVPI')]:assert math.isclose(actual,float(info[key]),abs_tol=1e-7)
print('Planning audit PASS; 99 scenario-policy rows, optimal expectation',expected,'EVPI',perfect-expected)
with (D/'mean_input_policies.csv').open() as f: ev_rows=list(csv.DictReader(f))
ev=max(ev_rows,key=lambda r:float(r['mean_input_net']))
ee=con.execute('SELECT SUM(prob*net) FROM scenarios WHERE policy=?',(ev['policy'],)).fetchone()[0]
assert ev['policy']==info['EV_policy']
assert math.isclose(float(ev['mean_input_net']),float(info['EV_objective']),abs_tol=1e-7)
assert math.isclose(ee,float(info['EEV']),abs_tol=1e-7)
assert math.isclose(expected-ee,float(info['VSS']),abs_tol=1e-7)
print('VSS audit PASS',ev['policy'],ee,expected-ee)
