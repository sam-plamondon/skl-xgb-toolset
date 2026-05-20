Copyright (c) 2024-2026 Samuel Plamondon

# Tools for building, comparing, and applying machine learning models

## General

These tools can be used to build machine learning models, compare them, and use them to make predictions.

Only tabular, numerical data can be used as input. The tools are not built to handle categorical data.

The tools are written in Python.

The available estimators are:

- scikit-learn (skl) random forest
- XGBoost

The following tools are available:

- skl_rf_train_or_predict.py and xgb_train_or_predict.py: train a model or make predictions using a previously-saved model with either skl random forest or XGBoost gradient boosting, respectively
- reduce_features.py: reduce the number of features in a training set while retaining the most important features
- ml_multi_validation.py and ml_multi_val_chrono.py: compare the performance of various machine learning estimators for a given dataset

Make sure all scripts in this repository are downloaded and saved in the same directory, as they call each other. All input files must be saved in the same directory as well.

The scripts are run via the command-line interpreter, with no arguments. Input parameters are defined via prompts in the command-line interpreter.

## skl_rf_train_or_predict.py and xgb_train_or_predict.py

These scripts can be used to either train a model, or to use a saved model to make predictions.

The user should provide a tabular, numerical dataset in CSV format.

If training, the model will be saved in JOBLIB format (for skl) or JSON format (for XGBoost). Please use the extensions ".joblib" or ".json", respectively, when defining the filename.

When training, the user has the option to perform k-fold cross-validation of their model. In this case, the model will not be saved to file.

## reduce_features.py

This script reads in a tabular, numerical dataset and reduces the number of features to a target value, or, by default, to 1/10th the number of examples in the dataset. It writes the resulting dataset to a new CSV file.

Features are prioritized by training a scikit-learn random forest model and using treeinterpreter to determine which features are the most predictive of the label.

The input CSV file should contain a header row.

## ml_multi_validation.py and ml_multi_val_chrono.py

These scripts read in multiple datasets containing tabular, numerical data, and use them to build machine learning models using 4 different estimators:

- scikit-learn random forest
- XGBoost with default hyperparameters
- XGBoost with Optuna-optimized hyperparameters
- XGBoost with Optuna-optimized hyperparameters, where the hyperparameter optimization is seeded with default (or close-to-default) hyperparameters

For each dataset, the number of features is first reduced if the user so desires. Model construction is then performed with each estimator. For ml_multi_validation.py, the model construction uses k-fold cross-validation. For ml_multi_val_chrono.py, a simple train/test split is applied where the training set is taken from the earlier rows of the input file and the test set from the remaining rows (the user decides the relative sizes of the two sets). Finally, regression statistics are calculated and presented.

The list of datasets to be analyzed should be saved in a CSV file named "test_sets.csv". It should have the following format:

```
X,Y
dataset_1_x_data.csv,dataset_1_y_data.csv
dataset_2_x_data.csv,dataset_2_y_data.csv
...
dataset_n_x_data.csv,dataset_n_y_data.csv
```

The X and Y data should be in separate CSV files. There should be a descriptive header row present in all cases.

During the feature reduction phase, the reduced datasets will be written to new CSV files, with the X and Y data combined into a single file. The name of the file will be generated automatically. Where the original X-data file was called "abc.csv", the reduced dataset will be called "abc_red.csv". If the script is re-run, it will skip over the feature reduction step for any cases where the reduced set is already present in the current working directory.

At the end of the run, a CSV file (with a name of your choice) will be written which contains statistics for each dataset.
