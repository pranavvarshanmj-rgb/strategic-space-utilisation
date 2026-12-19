"""Independent standard-library aggregation checks on the exported central scenarios."""
import csv, math
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parents[1]/'data'
with (D/'synthetic_blocks.csv').open() as f: rows=list(csv.DictReader(f))
with (D/'scenario_summary.csv').open() as f: expected=list(csv.DictReader(f))
blocks=defaultdict(list)
for row in rows: blocks[row['facility'],row['block']].append(row)
capacity=sum(float(v[0]['block_capacity_shared']) for v in blocks.values())
hours=sum(float(v[0]['block_hours_shared']) for v in blocks.values())
for field,ref in zip(('baseline_bookings','scenario_bookings'),expected):
    assert all(sum(float(r[field]) for r in v)<=float(v[0]['block_capacity_shared'])+1e-8 for v in blocks.values())
    b=sum(float(r[field]) for r in rows); a=sum(float(r[field])*float(r['attendance_probability']) for r in rows); rev=sum(float(r[field])*float(r['attendance_probability'])*float(r['yield_per_attendance']) for r in rows)
    demand=sum(float(r['requests']) for r in rows)
    rates=[]
    for group in sorted({r['cohort'] for r in rows}):
        g=[r for r in rows if r['cohort']==group]; rates.append(sum(float(r[field]) for r in g)/sum(float(r['requests']) for r in g))
    actual=dict(bookings=b,attended=a,unmet=demand-b,occupancy=a/capacity,revenue=rev,rpah=rev/hours,gap=max(rates)-min(rates))
    for k,v in actual.items(): assert math.isclose(v,float(ref[k]),rel_tol=1e-10,abs_tol=1e-8),(k,v,ref[k])
    print(field, 'PASS',actual)
