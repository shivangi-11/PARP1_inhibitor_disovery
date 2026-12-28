# PARP1_inhibitor_disovery

Supporting datasets, ML models, and virtual screening results for PARP1
inhibitor discovery and characterisation.

## Repository contents
| Folder | Contents |
|---|---|
| `datasets/` | Curated PARP1 dataset (`parp1_data`, 4102 compounds), scaffold counts, and `random_stratified/` and `scaffold-disjoint/` partitions. Each has one folder per fingerprint (`ap`, `maccs`, `morgan`, `rd`, `tt`) with train/validation/test files and trained models. |
| `scripts/` | Python modelling scripts (01-04), `common.py`, `run_all.py`, `requirements.txt`, similarity/scaffold analysis. |
| `results_maybridge_screening/` | Maybridge screening predictions and consensus hits for both splits. |
| `results_molecular_docking/` | Docking, clustering, Prime MM/GBSA results, top-30 list and final complexes. |
| `results_md_mmpbsa/` | Ligand RMSD from MD and MM/PBSA energies for the top 30 compounds. |

## Workflow and tools
| Step | Tool | In repository |
|---|---|---|
| 1. Curation, standardisation, fingerprints (MACCS, ECFP4, RDKit, topological torsion, atom-pair), SMOTE, 70:15:15 partitioning | KNIME | Output files in `datasets/` (training files are class-balanced and contain more rows than compounds) |
| 2. Feature selection (Boruta, RFECV), tuning, evaluation | Python | `scripts/01`-`04` |
| 3. Hard-voting ensembles; consensus = predicted active by >= 3 of 5 fingerprint ensembles (no probability threshold) | Python | `scripts/04_voting.py`, `results_maybridge_screening/` |
| 4. Docking (Glide SP/XP) and Prime MM/GBSA, **receptor PDB 5A00**; PDB 7AAD only for validation | Schrodinger 2024-3 | `results_molecular_docking/` |
| 5. MD (100 ns) and MM/PBSA | GROMACS 2024.1, g_mmpbsa | `results_md_mmpbsa/` |
| 6. Scaffold and similarity analysis (Tables S8) | Python + RDKit | `scripts/05_similarity_analysis.py` |

Steps 1, 4 and 5 are performed in graphical or commercial software and are
not scripted; their outputs are provided and the settings are given in the
manuscript Methods.

## Setup
```
pip install -r scripts/requirements.txt
```

## Reproducing the results
**Model performance (random and scaffold-disjoint):**
```
cd scripts
python run_all.py --root ../datasets
```
This runs steps 01-04 on every fingerprint folder, starting from the provided
train/validation/test files (random seed 42). Steps 02-03 are slow (hours).
`run_all.py` uses the default ensemble members for step 04, so run
the other ensembles explicitly:
```
python 04_voting.py --data_dir ../datasets/random_stratified/maccs  --models LGBM SVM XGB
python 04_voting.py --data_dir ../datasets/random_stratified/morgan --models LGBM ANN XGB SVM RF
python 04_voting.py --data_dir ../datasets/random_stratified/tt     --models SVM ANN KNN XGB LGBM
python 04_voting.py --data_dir ../datasets/random_stratified/rd     --models KNN SVM LGBM
```
(use `--models KNN SVM LGBM` for `rd`; repeat for `scaffold-disjoint`). The
atom-pair (`ap`) ensemble uses the default members (SVM ANN XGB KNN RF).

**Screening:** `04_voting.py --screen_file <library file>` applies a
fingerprint ensemble to the Maybridge file (`maybridge_data_maccs.csv`, etc.).

**Similarity analysis:** `python scripts/05_similarity_analysis.py` reproduces
Table S8 (requires RDKit).

