"""Regenerate synthetic data, check calculations and rebuild the PDF."""
from pathlib import Path
import subprocess, sys, shutil
ROOT=Path(__file__).resolve().parent
if shutil.which('xelatex') is None:
    raise SystemExit('Install XeLaTeX and Liberation fonts before running this script.')
for script in ('simulate.py','stochastic.py','robustness.py','verify_csv.py','audit_planning.py','format_figures.py','audit_manuscript.py'):
    subprocess.run([sys.executable,str(ROOT/'code'/script)],cwd=ROOT,check=True)
for _ in range(2):
    subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=ROOT,check=True)
log=(ROOT/'main.log').read_text(errors='replace')
assert 'There were undefined references' not in log and 'There were undefined citations' not in log
print('Reproduction complete: main.pdf')
