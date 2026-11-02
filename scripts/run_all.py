"""Run steps 01-04 for every folder under ROOT that contains the data CSVs.

Expected layout (any depth works), e.g.:
    ROOT/random_stratified/ap/{training,val,test}_data_final.csv
    ROOT/random_stratified/maccs/...
    ROOT/scaffold_disjoint/ap/...

Usage:
    python run_all.py --root .
    python run_all.py --root . --only scaffold_disjoint
    python run_all.py --root . --steps 03_tuning.py 04_voting.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

STEPS = ["01_baseline.py", "02_feature_selection.py", "03_tuning.py", "04_voting.py"]
HERE = Path(__file__).parent

p = argparse.ArgumentParser()
p.add_argument("--root", default=".", help="Folder containing random_stratified / scaffold_disjoint")
p.add_argument("--only", default=None, help="Only run folders whose path contains this text")
p.add_argument("--steps", nargs="+", default=STEPS)
args = p.parse_args()

folders = sorted({f.parent for f in Path(args.root).rglob("test_data_final.csv")
                  if "results" not in f.parts})
if args.only:
    folders = [f for f in folders if args.only in str(f)]
print("Found data folders:", *folders, sep="\n  ")

for folder in folders:
    for step in args.steps:
        print(f"\n##### {folder} :: {step}")
        r = subprocess.run([sys.executable, str(HERE / step), "--data_dir", str(folder)])
        if r.returncode != 0:
            print(f"!! {step} failed for {folder}; skipping remaining steps for it")
            break
