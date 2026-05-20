Copyright (c) 2024-2026 Samuel Plamondon

ml_multi_val_chrono.py

This script reads in multiple datasets containing tabular, numerical data, and uses them to build machine learning models using 4 different estimators:

- scikit-learn random forest
- XGBoost with default hyperparameters
- XGBoost with Optuna-optimized hyperparameters
- XGBoost with Optuna-optimized hyperparameters, where the hyperparameter optimization is seeded with default (or close-to-default) hyperparameters

For each dataset, the number of features is first reduced if the user so desires. A simple train/test split is applied where the training set is taken from the earlier rows of the input file and the test set from the remaining rows (the user decides the relative sizes of the two sets). Training and testing are performed on the respective sets. Finally, regression statistics are calculated and presented.

The list of datasets to be analyzed should be saved in a CSV file named "test_sets.csv". It should have the following format:

X,Y
dataset_1_x_data.csv,dataset_1_y_data.csv
dataset_2_x_data.csv,dataset_2_y_data.csv
...
dataset_n_x_data.csv,dataset_n_y_data.csv

The X and Y data should be in separate CSV files. There should be a descriptive header row present in all cases.

During the feature reduction phase, the reduced datasets will be written to new CSV files, with the X and Y data combined into a single file. The name of the file will be generated automatically. Where the original X-data file was called "abc.csv", the reduced dataset will be called "abc_red.csv". If "ml_multi_validation.py" is re-run, it will skip over the feature reduction step for any cases where the reduced set is already present in the current working directory.

At the end of the run, a CSV file (with a name of your choice) will be written which contains statistics for each dataset.

Input parameters are defined via prompts in the command-line interpreter.

This script imports functions from "xgb_utils.py", which can be found in the skl-xgb-toolset repository.
