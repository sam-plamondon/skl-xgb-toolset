# Copyright (c) 2024-2026 Samuel Plamondon

from xgb_utils import XGBoostModel, k_fold_cv, rmse_and_r2
import numpy as np
import pandas as pd

t_or_p = input('\nPlease enter "t" to train or "p" to predict: ')
csv_x_y = input("\nPlease enter the filename for the CSV file containing " +
                "the X data (with extension) (the Y data must also be " +
                "present if training): ")
y_head = input('\nPlease enter the header of the column in the above file ' +
               'containing the Y data (or hit Enter if no Y data present): ')

df = pd.read_csv(csv_x_y, dtype = np.float64)

x = df.drop(y_head, axis = 1)

if t_or_p == 't':
    
    device = input('\nPlease enter "cuda" to use GPU or "cpu" to use CPU: ')
    
    do_cv = input("\nDo you want to do k-fold cross-validation (y/n)? ")
    
    if do_cv == 'y':
        k = int(input("\nPlease enter the desired value of k: "))
    else:
        json_file = input("\nPlease enter the filename for the model file " +
                          "to be read or written (with extension): ")
    
    use_optuna = input(
        "\nDo you want to tune hyperparameters with Optuna (y/n)? ")
    
    if use_optuna == 'y':
        enqueue = input("\nDo you want to seed Optuna with default " +
                        "hyperparameters (y/n)? ")
    else:
        enqueue = 'y'
    
    y = np.array(df[y_head], dtype = np.float64)
    
    if do_cv == 'y':
        
        rmse_av, r2_av = k_fold_cv(
            x, y, k, 'xgb', True if use_optuna == 'y' else False,
            True if enqueue == 'y' else False, device)
    
    else:
        
        xgb_train = XGBoostModel(x, y, json_file)
        
        model = xgb_train.train(True if use_optuna == 'y' else False,
                                True if enqueue == 'y' else False, device)

elif t_or_p == 'p':
    
    csv_out = input("\nPlease enter the filename for the CSV file where " +
                    "the predictions will be saved (with extension): ")
    best_i = int(input("\nPlease enter the best iteration from training: "))
    
    xgb_test = XGBoostModel(x, json_file = json_file, best_i = best_i)
    
    y_pred = xgb_test.predict()
    
    df_out = pd.DataFrame(y_pred, columns = ['y_predictions'])
    df_out.to_csv(csv_out)
    
    if y_head != '':
        
        y = np.array(df[y_head], dtype = np.float64)
        rmse_and_r2(y, y_pred)

else:
    print("")
    raise ValueError('You must enter "t" to train or "p" to predict.')
