Copyright (c) 2024-2026 Samuel Plamondon

xgb_rf_train_or_predict.py

This script can be used to either train an XGBoost gradient boosting model, or to use a saved model to make predictions.

The user should provide a tabular, numerical dataset in CSV format.

If training, the model will be saved in JSON format. Please use the extension ".json" when defining the filename.

When training, the user has the option to perform k-fold cross-validation of their model. In this case, the model will not be saved to file.

Input parameters are defined via prompts in the command-line interpreter.

This script imports a class and functions from "xgb_utils.py", which can be found in the skl-xgb-toolset repository.
