Copyright (c) 2024-2026 Samuel Plamondon

reduce_features.py

This script reads in a tabular, numerical dataset and reduces the number of features to a target value, or, by default, to 1/10th the number of examples in the dataset. It writes the resulting dataset to a new CSV file.

Features are prioritized by training a scikit-learn random forest model and using treeinterpreter to determine which features are the most predictive of the label.

The input CSV file should contain a header row.

Input parameters are defined via prompts in the command-line interpreter.

This script imports a function from "xgb_utils.py", which can be found in the skl-xgb-toolset repository.
