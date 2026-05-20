# Copyright (c) 2024-2026 Samuel Plamondon

from xgb_utils import reduce_features, simple_val
import numpy as np
from os import path
import pandas as pd

device = input('\nPlease enter "cuda" to use GPU or "cpu" to use CPU: ')
target_str = input("\nPlease enter the target number of features " +
               "(or hit Enter to target 0.1 features per example): ")
min_len = int(input("\nPlease enter the minimum number of examples per set " +
                    "(smaller sets will be discarded): "))
f_test = float(input("\nPlease enter the percentage of the set to hold " +
              "back for testing (omit the percent sign): "))
out_file = input("\nPlease enter the filename for the output CSV file: ")

frac_train = 1 - f_test/100

if target_str == '':
    target = target_str
else:
    target = int(target_str)

set_names_x = []
set_names_y = []
lens = []
feat = []
labels = []
red_feat = []
red_sets = []
rf_rmse = []
rf_r2 = []
xgb_rmse = []
xgb_r2 = []
xgb_opt_rmse = []
xgb_opt_r2 = []
xgb_enq_rmse = []
xgb_enq_r2 = []
rf_rmse_rel = []
rf_r2_rel = []
xgb_rmse_rel = []
xgb_r2_rel = []
xgb_opt_rmse_rel = []
xgb_opt_r2_rel = []
xgb_enq_rmse_rel = []
xgb_enq_r2_rel = []

stats_dict = {
    'X filename': set_names_x,
    'Y filename': set_names_y,
    'Label': labels,
    'Example count': lens,
    'Feature count, original': feat,
    'Feature count, reduced': red_feat,
    'SKLearn random forest, RMSE': rf_rmse,
    'XGB w/ default hyperparameters, RMSE': xgb_rmse,
    'XGB w/ Optuna, RMSE': xgb_opt_rmse,
    'XGB w/ Optuna & default seeding, RMSE': xgb_enq_rmse,
    'SKLearn random forest, rel. RMSE (best = 1.0)': rf_rmse_rel,
    'XGB w/ default hyperparameters, rel. RMSE (best = 1.0)': xgb_rmse_rel,
    'XGB w/ Optuna, rel. RMSE (best = 1.0)': xgb_opt_rmse_rel,
    ('XGB w/ Optuna & default seeding, rel. RMSE ' +
     '(best = 1.0)'): xgb_enq_rmse_rel,
    'SKLearn random forest, R^2': rf_r2,
    'XGB w/ default hyperparameters, R^2': xgb_r2,
    'XGB w/ Optuna, R^2': xgb_opt_r2,
    'XGB w/ Optuna & default seeding, R^2': xgb_enq_r2,
    'SKLearn random forest, rel. R^2 (best = 1.0)': rf_r2_rel,
    'XGB w/ default hyperparameters, rel. R^2 (best = 1.0)': xgb_r2_rel,
    'XGB w/ Optuna, rel. R^2 (best = 1.0)': xgb_opt_r2_rel,
    'XGB w/ Optuna & default seeding, rel. R^2 (best = 1.0)': xgb_enq_r2_rel
    }

test_sets = pd.read_csv('test_sets.csv', dtype = str)

print("\n----------\n\nReducing features to 1/10th the number of examples...")

for i in range(len(test_sets['X'])):
    
    print("\n\n\nReducing features of " + test_sets['X'][i] + "...")
    
    red_file = (test_sets['X'][i].split('.')[0] +
                "_red." + test_sets['X'][i].split('.')[1])
    
    x_df = pd.read_csv(test_sets['X'][i], dtype = np.float64)
    y_df = pd.read_csv(test_sets['Y'][i], dtype = np.float64)
    
    len_i = len(x_df.index)
    
    if path.isfile(red_file):
        
        red_df = pd.read_csv(red_file, dtype = np.float64)
        
        print("\nReduced set previously written to file (" + red_file +
              "); reading file in.\n\n\n")
    
    else:
        
        if len_i < min_len:
            
            print("\nSet " + test_sets['X'][i] +
                  " does not have enough examples; discarded.")
            continue
        
        x_y_df = pd.concat([x_df, y_df], axis = 1)
        
        red_df = reduce_features(x_y_df, y_df.columns[0], target)
        
        red_df.to_csv(red_file, index = False)
        
        print("\nFeature reduction of " + test_sets['X'][i] + " (" +
          y_df.columns[0] + ") complete.\n\n\n")
        print("\nReduced set written to file (" + red_file + ").\n\n\n")
    
    set_names_x.append(test_sets['X'][i])
    set_names_y.append(test_sets['Y'][i])
    lens.append(len_i)
    feat.append(len(x_df.columns))
    labels.append(y_df.columns[0])
    red_feat.append(len(red_df.columns) - 1)
    red_sets.append(red_df)

print("\nFeature reduction complete.\n\n----------\n")

range_red_sets = range(len(red_sets))

print("\n----------\n\nPerforming validation:")

for i in range_red_sets:
    
    x = red_sets[i].drop(labels[i], axis = 1)
    y = np.array(red_sets[i][labels[i]], dtype = np.float64)
    
    split_i = round(len(y)*frac_train)
    
    x_train = x.iloc[:split_i]
    y_train = y[:split_i]
    x_test = x.iloc[split_i:]
    y_test = y[split_i:]
    
    print('\nPerforming validation of "' + labels[i] +
          '" with SKLearn random forest...')
    
    rmse, r2 = simple_val(x_train, y_train, x_test, y_test, 'rf')
    
    rf_rmse.append(rmse)
    rf_r2.append(r2)
    
    print('\nValidation of "' + labels[i] + '" with SKLearn random forest ' +
          'complete.\n\n\n')
    
    print('\nPerforming validation of "' + labels[i] +
          '" with XGBoost (default hyperparameters)...')
    
    rmse, r2 = simple_val(
        x_train, y_train, x_test, y_test, 'xgb', tune = False, device = device)
    
    xgb_rmse.append(rmse)
    xgb_r2.append(r2)
    
    print('\nValidation of "' + labels[i] +
          '" with XGBoost (default hyperparameters) complete.\n\n\n')
    
    print('\nPerforming validation of "' + labels[i] +
          '" with XGBoost (Optuna-optimized hyperparameters)...')
    
    rmse, r2 = simple_val(x_train, y_train, x_test, y_test, 'xgb', tune = True,
                          enqueue = False, device = device)
    
    xgb_opt_rmse.append(rmse)
    xgb_opt_r2.append(r2)
    
    print('\nValidation of "' + labels[i] +
          '" with XGBoost (Optuna-optimized hyperparameters) complete.\n\n\n')
    
    print('\nPerforming validation of "' + labels[i] +
          '" with XGBoost (Optuna-optimized hyperparameters and seeding of ' +
          'default hyperparameters)...')
    
    rmse, r2 = simple_val(x_train, y_train, x_test, y_test, 'xgb',
                          tune = True, enqueue = True, device = device)
    
    xgb_enq_rmse.append(rmse)
    xgb_enq_r2.append(r2)
    
    print('\nValidation of "' + labels[i] +
          '" with XGBoost (Optuna-optimized hyperparameters and seeding of ' +
          'default hyperparameters) complete.\n\n\n')

print("\nValidation complete.\n\n----------\n")
    
for i in range_red_sets:
    
    min_rmse = min(rf_rmse[i], xgb_rmse[i], xgb_opt_rmse[i], xgb_enq_rmse[i])
    
    rf_rmse_rel.append(min_rmse/rf_rmse[i])
    xgb_rmse_rel.append(min_rmse/xgb_rmse[i])
    xgb_opt_rmse_rel.append(min_rmse/xgb_opt_rmse[i])
    xgb_enq_rmse_rel.append(min_rmse/xgb_enq_rmse[i])
    
    max_r2 = max(rf_r2[i], xgb_r2[i], xgb_opt_r2[i], xgb_enq_r2[i])
    
    rf_r2_rel.append(rf_r2[i]/max_r2)
    xgb_r2_rel.append(xgb_r2[i]/max_r2)
    xgb_opt_r2_rel.append(xgb_opt_r2[i]/max_r2)
    xgb_enq_r2_rel.append(xgb_enq_r2[i]/max_r2)

rf_rmse_av = np.mean(rf_rmse)
rf_r2_av = np.mean(rf_r2)
rf_rmse_rel_av = np.mean(rf_rmse_rel)
rf_r2_rel_av = np.mean(rf_r2_rel)
rf_rmse_med = np.median(rf_rmse)
rf_r2_med = np.median(rf_r2)
rf_rmse_rel_med = np.median(rf_rmse_rel)
rf_r2_rel_med = np.median(rf_r2_rel)

xgb_rmse_av = np.mean(xgb_rmse)
xgb_r2_av = np.mean(xgb_r2)
xgb_rmse_rel_av = np.mean(xgb_rmse_rel)
xgb_r2_rel_av = np.mean(xgb_r2_rel)
xgb_rmse_med = np.median(xgb_rmse)
xgb_r2_med = np.median(xgb_r2)
xgb_rmse_rel_med = np.median(xgb_rmse_rel)
xgb_r2_rel_med = np.median(xgb_r2_rel)

xgb_opt_rmse_av = np.mean(xgb_opt_rmse)
xgb_opt_r2_av = np.mean(xgb_opt_r2)
xgb_opt_rmse_rel_av = np.mean(xgb_opt_rmse_rel)
xgb_opt_r2_rel_av = np.mean(xgb_opt_r2_rel)
xgb_opt_rmse_med = np.median(xgb_opt_rmse)
xgb_opt_r2_med = np.median(xgb_opt_r2)
xgb_opt_rmse_rel_med = np.median(xgb_opt_rmse_rel)
xgb_opt_r2_rel_med = np.median(xgb_opt_r2_rel)

xgb_enq_rmse_av = np.mean(xgb_enq_rmse)
xgb_enq_r2_av = np.mean(xgb_enq_r2)
xgb_enq_rmse_rel_av = np.mean(xgb_enq_rmse_rel)
xgb_enq_r2_rel_av = np.mean(xgb_enq_r2_rel)
xgb_enq_rmse_med = np.median(xgb_enq_rmse)
xgb_enq_r2_med = np.median(xgb_enq_r2)
xgb_enq_rmse_rel_med = np.median(xgb_enq_rmse_rel)
xgb_enq_r2_rel_med = np.median(xgb_enq_r2_rel)

print("\n----------\n\nResults:")

print("\n" + str(len(red_sets)) + " sets were tested.")

print("\nAverage RMSE:")
print("\nSKL random forest: " + str(rf_rmse_av))
print("XGB w/ default hyperparameters: " + str(xgb_rmse_av))
print("XGB w/ Optuna: " + str(xgb_opt_rmse_av))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_rmse_av))

print("\nMedian RMSE:")
print("\nSKL random forest: " + str(rf_rmse_med))
print("XGB w/ default hyperparameters: " + str(xgb_rmse_med))
print("XGB w/ Optuna: " + str(xgb_opt_rmse_med))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_rmse_med))

print("\nAverage relative RMSE " +
      "(1.0 indicates a model that is the best performer in all sets):")
print("\nSKL random forest: " + str(rf_rmse_rel_av))
print("XGB w/ default hyperparameters: " + str(xgb_rmse_rel_av))
print("XGB w/ Optuna: " + str(xgb_opt_rmse_rel_av))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_rmse_rel_av))

print("\nMedian relative RMSE " +
      "(1.0 indicates a model that is the best performer in >1/2 of sets):")
print("\nSKL random forest: " + str(rf_rmse_rel_med))
print("XGB w/ default hyperparameters: " + str(xgb_rmse_rel_med))
print("XGB w/ Optuna: " + str(xgb_opt_rmse_rel_med))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_rmse_rel_med))

print("\nAverage R^2:")
print("\nSKL random forest: " + str(rf_r2_av))
print("XGB w/ default hyperparameters: " + str(xgb_r2_av))
print("XGB w/ Optuna: " + str(xgb_opt_r2_av))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_r2_av))

print("\nMedian R^2:")
print("\nSKL random forest: " + str(rf_r2_med))
print("XGB w/ default hyperparameters: " + str(xgb_r2_med))
print("XGB w/ Optuna: " + str(xgb_opt_r2_med))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_r2_med))

print("\nAverage relative R^2 " +
      "(1.0 indicates a model that is the best performer in all sets):")
print("\nSKL random forest: " + str(rf_r2_rel_av))
print("XGB w/ default hyperparameters: " + str(xgb_r2_rel_av))
print("XGB w/ Optuna: " + str(xgb_opt_r2_rel_av))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_r2_rel_av))

print("\nMedian relative R^2 " +
      "(1.0 indicates a model that is the best performer in >1/2 of sets):")
print("\nSKL random forest: " + str(rf_r2_rel_med))
print("XGB w/ default hyperparameters: " + str(xgb_r2_rel_med))
print("XGB w/ Optuna: " + str(xgb_opt_r2_rel_med))
print("XGB w/ Optuna & default seeding: " + str(xgb_enq_r2_rel_med))

stats_df = pd.DataFrame.from_dict(stats_dict)
stats_df.to_csv(out_file, index = False)

print("\n\n\n\n\n")
