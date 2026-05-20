# Copyright (c) 2024-2026 Samuel Plamondon

from xgb_utils import k_fold_cv, rmse_and_r2
from joblib import dump, load
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

t_or_p = input('\nPlease enter "t" to train or "p" to predict: ')
csv_x_y = input("\nPlease enter the filename for the CSV file containing " +
                "the X data (with extension) (the Y data must also be " +
                "present if training): ")
y_head = input('\nPlease enter the header of the column in the above file ' +
               'containing the Y data (or hit Enter if no Y data present): ')

df = pd.read_csv(csv_x_y, dtype = np.float64)

x = df.drop(y_head, axis = 1)

if t_or_p == 't':
    
    do_cv = input("\nDo you want to do k-fold cross-validation (y/n)? ")
    
    if do_cv == 'y':
        k = int(input("\nPlease enter the desired value of k: "))
    else:
        joblib_file = input("\nPlease enter the filename for the model " +
                          "file to be read or written (with extension): ")
    
    y = np.array(df[y_head], dtype = np.float64)
    
    
    if do_cv == 'y':
        
        rmse_av, r2_av = k_fold_cv(x, y, k, 'rf')
    
    else:
        
        rf_train = RandomForestRegressor(n_estimators = 500, random_state = 0,
                                         oob_score = True, n_jobs = -1)
        
        rf_train.fit(x.values, y)
        
        dump(rf_train, joblib_file)

elif t_or_p == 'p':
    
    csv_out = input("\nPlease enter the filename for the CSV file where " +
                    "the predictions will be saved (with extension): ")
    
    rf_test = load(joblib_file)
    
    y_pred = rf_test.predict(x.values)
    
    df_out = pd.DataFrame(y_pred, columns = ['y_predictions'])
    df_out.to_csv(csv_out)
    
    if y_head != '':
        
        y = np.array(df[y_head], dtype = np.float64)
        rmse_and_r2(y, y_pred)

else:
    print("")
    raise ValueError('You must enter "t" to train or "p" to predict.')
