"""Robustness experiments: route-order sensitivity, greedy-vs-LP benchmark on
randomised synthetic facilities, and information-value diagnostics.
All instances are fictional and generated from a fixed seed."""
from itertools import permutations, product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import simulate as S

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / 'data'
SEED = 20261213
N_BENCH = 300      # randomised facilities for the greedy-vs-LP benchmark
N_VSS = 30         # randomised facilities for the two-stage diagnostics
Q = S.q
SCEN = [(d, a, pd_ * pa) for d, pd_ in [(.8, .25), (1., .5), (1.2, .25)] for a, pa in [(.3, .25), (.6, .5), (.9, .25)]]
COST = 2.0


def split(req, cap):
    dem = req.sum(axis=2)
    ratio = np.divide(cap, dem, out=np.ones_like(cap), where=dem > 0)
    b = req * np.minimum(1, ratio)[:, :, None]
    return b, req - b


def greedy(req, cap, accept, routes, guard=True, tol=.02):
    b, unmet = split(req, cap)
    out = b.copy(); budget = unmet * accept
    for f, t, g, s in routes:
        el = budget[f, t].copy(); spare = max(0., cap[g, s] - out[g, s].sum()); amt = min(el.sum(), spare)
        if amt > 1e-10:
            delta = el * amt / el.sum(); out[g, s] += delta; budget[f, t] -= delta
    den = req.sum(axis=(0, 1)); before = b.sum(axis=(0, 1)) / den; after = out.sum(axis=(0, 1)) / den
    reverted = False
    if guard and ((after < before - 1e-9).any() or np.ptp(after) > np.ptp(before) + tol + 1e-9):
        out = b.copy(); reverted = True
    return b, out, reverted


def lp(req, cap, accept, services, active, payoff_fn, guard=True, tol=.02):
    """Same-service evening-to-earlier redirection LP (as in the two-stage model)."""
    b, unmet = split(req, cap); den = req.sum(axis=(0, 1)); before = b.sum(axis=(0, 1)) / den
    arcs = [(f, t, g) for f in services for t in (0, 1) for g in range(4)]
    A = []; rhs = []
    for f in services:
        for g in range(4):
            A.append([float(i == f and k == g) for i, j, k in arcs]); rhs.append(accept * unmet[f, 2, g])
        for t in (0, 1):
            A.append([float(i == f and j == t) for i, j, k in arcs]); rhs.append(max(0., cap[f, t] - b[f, t].sum()))
    if guard:
        for g in range(4):
            for h in range(4):
                if g != h:
                    A.append([float(k == g) / den[g] - float(k == h) / den[h] for i, j, k in arcs])
                    rhs.append(np.ptp(before) + tol - before[g] + before[h])
    pay = np.array([payoff_fn(f, g) for f, t, g in arcs])
    bounds = [(0, None) if f in active else (0, 0) for f, t, g in arcs]
    sol = linprog(-pay, A_ub=A, b_ub=rhs, bounds=bounds, method='highs'); assert sol.success
    x = b.copy()
    for (f, t, g), v in zip(arcs, sol.x): x[f, t, g] += v
    return b, x, float(pay @ sol.x)


def gen(rng):
    c = rng.integers(40, 161, size=5).astype(float)
    cap = np.repeat(c[:, None], 3, axis=1)
    mult = np.column_stack([rng.uniform(.25, .7, 5), rng.uniform(.25, .7, 5), rng.uniform(.8, 1.9, 5)])
    dem = cap * mult
    shares = np.vstack([rng.dirichlet([3, 2, 3, 1.5]) for _ in range(5)])
    price = rng.uniform(4, 18, 5); fixed = rng.uniform(15, 35, 5); budget = rng.uniform(50, 130)
    return dem[:, :, None] * shares[:, None, :], cap, price, fixed, budget


def contribution(x, b, price):
    return float((((x - b) * Q).sum(axis=2) * (price[:, None] - COST)).sum())


# ---- A. Route-order sensitivity on the central synthetic facility -----------
rng = np.random.default_rng(SEED)
req0, cap0 = S.req, S.cap
ref = greedy(req0, cap0, .60, S.routes)
assert abs((req0.sum() - ref[1].sum()) - 51.2) < 1e-9
unserved = []
for perm in permutations(range(len(S.routes))):
    _, out, _ = greedy(req0, cap0, .60, [S.routes[i] for i in perm])
    unserved.append(req0.sum() - out.sum())
unserved = np.array(unserved)
order = pd.DataFrame([dict(orders_tested=len(unserved), default_unserved=51.2, min_unserved=unserved.min(),
                           max_unserved=unserved.max(), share_equal_default=float(np.mean(np.abs(unserved - 51.2) < 1e-9)))])
order.to_csv(D / 'robustness_route_order.csv', index=False)

# ---- B. Greedy heuristic vs LP on randomised facilities ---------------------
same_service = [(f, 2, f, s) for f in range(5) for s in (1, 0)]
rows = []
for k in range(N_BENCH):
    req, cap, price, fixed, budget = gen(rng); acc = rng.choice([.3, .6, .9])
    b, out, rev = greedy(req, cap, acc, same_service)
    pay = lambda f, g: Q[g] * (price[f] - COST)
    _, xg, vg = lp(req, cap, acc, range(5), range(5), pay, True)
    _, xn, vn = lp(req, cap, acc, range(5), range(5), pay, False)
    _, xb, _ = lp(req, cap, acc, range(5), range(5), lambda f, g: 1., True)
    _, _, vg0 = lp(req, cap, acc, range(5), range(5), pay, True, 0.0)
    _, _, rev0 = greedy(req, cap, acc, same_service, True, 0.0)
    unmet0 = req.sum() - b.sum()
    rows.append(dict(instance=k, acceptance=acc, unserved_baseline=unmet0,
                     unserved_greedy=req.sum() - out.sum(), unserved_lp=req.sum() - xb.sum(),
                     contribution_greedy=contribution(out, b, price), contribution_lp=vg, contribution_lp_noguard=vn,
                     greedy_reverted=rev, guard_binds=(vn - vg) > 1e-7, guard_binds_tol0=(vn - vg0) > 1e-7, greedy_reverted_tol0=rev0,
                     gap_baseline=np.ptp(b.sum(axis=(0, 1)) / req.sum(axis=(0, 1))),
                     gap_greedy=np.ptp(out.sum(axis=(0, 1)) / req.sum(axis=(0, 1)))))
bench = pd.DataFrame(rows); bench.to_csv(D / 'robustness_instances.csv', index=False)

# ---- C. Two-stage diagnostics on randomised facilities ----------------------
def recourse_value(req_f, cap, price, fixed, active, d, a):
    r = req_f * d
    pay = lambda f, g: Q[g] * (price[f] - COST)
    b, x, v = lp(r, cap, a, range(5), active, pay, True)
    return v - sum(fixed[f] for f in active)

md = sum(d * p for d, a, p in SCEN); ma = sum(a * p for d, a, p in SCEN)
vrows = []
for k in range(N_VSS):
    req, cap, price, fixed, budget = gen(rng)
    pols = [tuple(f for f, bit in zip(range(5), bits) if bit) for bits in product([0, 1], repeat=5)]
    pols = [p for p in pols if sum(fixed[f] for f in p) <= budget]
    val = {p: [recourse_value(req, cap, price, fixed, p, d, a) for d, a, _ in SCEN] for p in pols}
    pr = np.array([p for _, _, p in SCEN])
    exp = {p: float(pr @ np.array(v)) for p, v in val.items()}
    rp = max(exp.values()); best = max(exp, key=exp.get)
    wait_see = float(pr @ np.array([max(val[p][i] for p in pols) for i in range(9)]))
    mean_val = {p: recourse_value(req, cap, price, fixed, p, md, ma) for p in pols}
    ev_pol = max(mean_val, key=mean_val.get); eev = exp[ev_pol]
    vrows.append(dict(instance=k, feasible_policies=len(pols), RP=rp, EVPI=wait_see - rp, EEV=eev, VSS=rp - eev,
                      same_policy=(ev_pol == best), prob_loss_best=float(sum(pr[i] for i in range(9) if val[best][i] < -1e-8))))
vss = pd.DataFrame(vrows); vss.to_csv(D / 'robustness_vss.csv', index=False)

# ---- Summary table ----------------------------------------------------------
gap_c = (bench.contribution_lp - bench.contribution_greedy)
pos = bench.contribution_lp > 1e-9
summary = pd.DataFrame([dict(
    instances_benchmark=N_BENCH,
    mean_unserved_cut_greedy_pct=100 * float(((bench.unserved_baseline - bench.unserved_greedy) / bench.unserved_baseline.where(bench.unserved_baseline > 0)).mean()),
    share_greedy_equals_lp_bookings=float(np.mean(np.abs(bench.unserved_greedy - bench.unserved_lp) < 1e-6)),
    mean_contribution_ratio_greedy_to_lp=float((bench.contribution_greedy[pos] / bench.contribution_lp[pos]).mean()),
    min_contribution_ratio_greedy_to_lp=float((bench.contribution_greedy[pos] / bench.contribution_lp[pos]).min()),
    share_guardrail_binds=float(bench.guard_binds.mean()),
    share_greedy_reverted=float(bench.greedy_reverted.mean()),
    share_guardrail_binds_tol0=float(bench.guard_binds_tol0.mean()),
    share_greedy_reverted_tol0=float(bench.greedy_reverted_tol0.mean()),
    instances_two_stage=N_VSS,
    share_vss_positive=float((vss.VSS > 1e-7).mean()),
    mean_vss=float(vss.VSS.mean()), max_vss=float(vss.VSS.max()),
    mean_evpi=float(vss.EVPI.mean()), max_evpi=float(vss.EVPI.max()),
    share_ev_policy_equals_optimum=float(vss.same_policy.mean()))])
summary.to_csv(D / 'robustness_summary.csv', index=False)
print(order.to_string(index=False)); print(summary.T.to_string())
