# Scaffold-Disjoint Dataset

This directory contains the PARP1 dataset partitioned using
a scaffold-disjoint splitting strategy.

The partitioning was performed to separate compounds
according to their molecular scaffolds across the
training, validation, and test subsets.

This strategy was used to assess model generalisation
towards structurally distinct compounds.

## Contents

### Dataset Files
- training_data_final.csv
- val_data_final.csv
- test_data_final.csv

### Trained Models

This directory contains the corresponding trained
machine learning models saved in Joblib (.joblib) format.

The models were developed using the scaffold-disjoint
partition and evaluated independently of the
random stratified models.

## Model Information

The saved files include the selected classifiers and
fingerprint-based models developed during the study.

Models can be loaded using the Python Joblib library.
