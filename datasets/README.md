# PARP1 Dataset

This directory contains the curated PARP1 inhibitor dataset, scaffold counts under both splits and
the corresponding dataset partitions used for machine learning
model development and evaluation.

Two data partitioning strategies were employed:

1. Random stratified split
2. Scaffold-disjoint split

Each partition includes the training, validation, and test datasets
along with the corresponding trained machine learning models.

## Directory Structure

- random_stratified/
  - Training, validation, and test datasets
  - Trained machine learning models (.joblib)

- scaffold_disjoint/
  - Training, validation, and test datasets
  - Trained machine learning models (.joblib)

The datasets contain molecular structures represented by SMILES,
activity labels, and the associated molecular features used
for model development.

The two partitioning strategies are maintained separately to
support independent model training and performance evaluation.
