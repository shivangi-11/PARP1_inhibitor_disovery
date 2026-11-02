# Random Stratified Dataset

This directory contains the PARP1 dataset partitioned using
a random stratified splitting strategy.

The dataset was divided into training, validation, and test
subsets while maintaining the activity-class distribution.
The data has been preprocessed using KNIME analytics platform

## Contents

### Dataset Files
- training_data_final.csv
- validation_data_final.csv
- test_data_final.csv

### Trained Models

This directory also contains the top trained machine learning
models per fingerprint saved in Joblib (.joblib) format.

The models correspond to the random stratified dataset
partition and were used for model evaluation and
performance comparison.

## Model Information

The saved models include the selected classifiers and
fingerprint-based models developed during the study.

Models can be loaded using the Python Joblib library.
