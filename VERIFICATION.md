# Computational and presentation verification

The article uses a hypothetical "Facility X". All operational results are calculations under stipulated assumptions, not empirical estimates.

## Run record (preprint v1)

- Command: `python reproduce.py` (runs `simulate.py`, `stochastic.py`, `robustness.py`, `verify_csv.py`, `audit_planning.py`, `format_figures.py`, `audit_manuscript.py`, then XeLaTeX; a further pass was run to settle cross-references).
- Environment: Python 3.12.3, numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, matplotlib 3.11.2 (newer than the pinned versions in `requirements.txt`; all audits passed with them). XeLaTeX with Liberation fonts.
- Result: completed without error; 11 A4 pages; no undefined references or citations.

| Check | Result |
|---|---|
| All eight manuscript tables against CSV outputs, at displayed precision | Pass |
| Abstract counts, utilisation, access gap, expected contribution, loss probability | Pass |
| Independent baseline and STRIVE aggregation from CSV | Pass |
| SQLite audit of 99 policy-scenario combinations (11 feasible policies x 9 scenarios) | Pass |
| Expected optimum 143.828; EVPI 1.4311; EEV 143.828; VSS 0 | Pass |
| Citation and cross-reference labels | Pass |
| Robustness table and text against `robustness_summary.csv` | Pass |
| Selected prose numbers (Sections 5.2--5.3) against CSVs | Pass |
| Route-order test: all 40,320 orderings give 51.2 unserved requests | Pass |
| Regenerated CSVs vs. shipped CSVs | Identical up to floating-point noise in the last digits |

Numbers printed in the article are rounded from the full-precision CSVs in `data/` (for example 143.828 is printed as 143.83, and EVPI 1.4311 as 1.43).

`audit_manuscript.py` checks the numeric table cells, the abstract figures, selected prose numbers in Sections 5.2--5.3 and the robustness table, and all cross-references and citations. It is not a full proofread of the prose, which the author should still read.

## Limits

These checks show that the implementation follows its specification. They do not validate the model against real facilities, and the methodology has not been peer reviewed. No institutional endorsement is claimed.
