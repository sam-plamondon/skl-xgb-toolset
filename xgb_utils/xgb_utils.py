# Copyright (c) 2024-2026 Samuel Plamondon

import numpy as np
import optuna
import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from treeinterpreter import treeinterpreter as ti
import xgboost as xgb

class XGBoostModel(object):
    
    def __init__(self, x, y = '', json_file = '', json_direc = os.getcwd()):
        
        '''
        x: 2-dimensional array-like object (numpy array, Pandas DataFrame,
            etc.) with m columns of features and n rows of examples (all
            floats)
        y: 1-dimensional array-like object with n rows of numeric labels (can
            be omitted if testing only)
        json_file: string, filename of model JSON file to be read (if testing)
            or written (if training); can be left blank if training when you
            do not wish to save the model (for example, when performing cross-
            validation)
        json_direc: string, directory of JSON file to be read or written
            (default is current working directory)
        
        This object can be used for either training an XGBoost model or for
            predicting using an already-built XGBoost model.
        '''
        
        if isinstance(x, pd.DataFrame):
            self.x = x.values
        else:
            self.x = x
        
        self.y = y
        
        if json_file == '':
            self.json_path = json_file
        else:
            if json_direc[-1] != '\\' and json_direc[-1] != '/':
                if '\\' in json_direc:
                    json_direc += '\\'
                elif '/' in json_direc:
                    json_direc += '/'
            self.json_path = json_direc + json_file
    
    @staticmethod
    def objective(trial, x_train, y_train, device):
        
        '''
        Optuna's objective function.
        '''
        
        # The ranges for these parameters were taken from Optuna's website.
        param = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'eta': trial.suggest_float('eta', 1e-8, 1.0, log = True),
            'max_depth': trial.suggest_int('max_depth', 3, 9, step = 2),
            'subsample': trial.suggest_float('subsample', 0.2, 1.0),
            'colsample_bytree': trial.suggest_float(
                'colsample_bytree', 0.2, 1.0),
            'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log = True),
            'min_child_weight': trial.suggest_int(
                'min_child_weight', 2, 10),
            'lambda': trial.suggest_float('lambda', 1e-8, 1.0, log = True),
            'alpha': trial.suggest_float('alpha', 1e-8, 1.0, log = True),
            'device': device
            }
        
        dtrain = xgb.DMatrix(x_train, label = y_train)
        
        pruning_callback = optuna.integration.XGBoostPruningCallback(
            trial, 'test-rmse')
        
        history = xgb.cv(
            param, dtrain, nfold = 5, num_boost_round = 100,
            early_stopping_rounds = 50, callbacks = [pruning_callback],
            seed = 71)
        
        rmse = min(history['test-rmse-mean'].values)
        
        return rmse
    
    def optuna_opt(self, x_train, y_train, enqueue, device):
        
        '''
        x_train: 2-dimensional array-like object (numpy array, Pandas
            DataFrame, etc.) with m columns of features and n rows of examples
            (all floats)
        y_train: 1-dimensional array-like object with n rows of numeric labels
        enqueue: True if you would like to seed Optuna optimization with
            default (or near-default where the default isn't compatible)
            parameter values
        returns: best_params, a dictionary containing the hyperparameters that
            were optimized as keys and their optimized values as entries
        '''
        
        print("\nPerforming Optuna hyperparameter optimization...\n")
        
        study = optuna.create_study(direction = 'minimize')
        
        if enqueue:
            
            # This seeds the optimization with default values.
            study.enqueue_trial({
                'eta': 0.3,
                'max_depth': 6,
                'subsample': 1.0,
                'colsample_bytree': 1.0,
                'gamma': 1e-8, # Default (0.0) doesn't work with log = true.
                'min_child_weight': 1,
                'lambda': 1.0,
                'alpha': 1e-8 # Default (0.0) doesn't work with log = true.
                })
        
        study.optimize(
            lambda trial: self.objective(trial, x_train, y_train, device),
            n_trials = 100)
        
        best_params = study.best_params
        best_params['objective'] = 'reg:squarederror'
        best_params['device'] = device
        best_rmse = study.best_value
        
        print("\nBest hyperparameters: ", best_params)
        print("Best RMSE: ", best_rmse)
        
        return best_params
        
    def train(self, tune = True, enqueue = True, device = 'cuda'):
        
        '''
        tune: True if you would like to do hyperparameter optimization with
            Optuna (default)
        enqueue: True if you would like to seed Optuna optimization with
            default (or near-default where the default isn't compatible)
            parameter values (default: True)
        device: 'cuda' (default) if the device will be run on a CUDA-enabled
            GPU, or 'cpu' if training will be run on a CPU
        
        Builds a prediction model and saves it to a JSON file.
        
        returns: model, the XGBoost model
        '''
        
        if type(self.y) == str:
            
            raise ValueError("You didn't provide any y values for training ",
                             "the XGBoost model.")
        
        dtrain = xgb.DMatrix(self.x, label = self.y)
        
        if tune:
            best_params = self.optuna_opt(self.x, self.y, enqueue, device)
        
        print("\nBuilding XGBoost model...\n")
        
        dtrain = xgb.DMatrix(self.x, label = self.y)
        
        if tune:
            
            when_to_stop = xgb.cv(
                best_params, dtrain, num_boost_round = 100000,
                early_stopping_rounds = 50, nfold = 5, seed = 71,
                verbose_eval = True)
            
            n_rounds = round((when_to_stop.shape[0])/(1 - 1/5))
            
            model = xgb.train(best_params, dtrain, num_boost_round = n_rounds)
        
        else:
            
            when_to_stop = xgb.cv(
                {'device': device}, dtrain, num_boost_round = 100000,
                early_stopping_rounds = 50, nfold = 5, seed = 71,
                verbose_eval = True)
            
            n_rounds = round((when_to_stop.shape[0])/(1 - 1/5))
            
            model = xgb.train({'device': device}, dtrain,
                              num_boost_round = n_rounds, verbose_eval = True)
        
        print("\nXGBoost model construction complete.")
        
        if self.json_path != '':
            
            model.save_model(self.json_path)
            
            print("\nXGBoost model saved to file (" + self.json_path + ").\n")
        
        return model
        
    def predict(self, model = ''):
        
        '''
        model: XGBoost model, can be left blank if loading from file (default)
        
        Predicts a set of values using a saved model.
        
        returns: y_pred, a one-dimensional numpy array containing the
            predicted numeric labels
        '''
        
        
        if type(model) == str:
            
            model = xgb.Booster()
            model.load_model(self.json_path)
            print("\nXGBoost model loaded (" + self.json_path + ").")
        
        dtest = xgb.DMatrix(self.x)
        
        print("\nRunning prediction...")
        
        y_pred = model.predict(dtest)
        
        print("\nPrediction complete.\n")
        
        return y_pred

def rmse_and_r2(y, y_pred):
    
    '''
    y: 1-dimensional array-like object with n rows of known numeric labels
    y_pred: 1-dimensional array-like object with n rows of predicted numeric
        labels
    returns:
        - rmse: the root-mean-squared error (RMSE) between known and predicted
            labels (float)
        - r2: the coefficient of determination (R^2) between known and
            predicted labels (float)
    '''
    
    rmse = root_mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    print("\nRMSE: " + str(rmse))
    print("R^2: " + str(r2))
    
    return rmse, r2

def k_fold_cv(x, y, k = 5, model_type = 'xgb', tune = True, enqueue = True,
              device = 'cuda'):
    
    '''
    x: 2-dimensional Pandas DataFrame with m columns of features and n rows of
        examples (all floats)
    y: 1-dimensional numpy array with n rows of numeric labels
    k: int, number of splits to make for cross-validation (default: 5)
    model_type: "xgb" for an XGBoost model (default) or "rf" for SKLearn
        random forest model
    tune: True if you would like to do hyperparameter optimization with Optuna
        (default) (can be ignored for random forest)
    enqueue: True if you would like to seed Optuna optimization with
        default (or near-default where the default isn't compatible)
        parameter values (default: True) (can be ignored for random forest)
    device: 'cuda' (default) if the device will be run on a CUDA-enabled
        GPU, or 'cpu' if training will be run on a CPU (can be ignored for
        random forest)
    
    Performs k-fold cross-validation and reports RMSE and R^2 values.
    
    returns:
        - rmse_av: float, average RMSE value from the k cross-validation runs
        - r2_av: float, average R^2 value from the k cross-validation runs
    '''
    print("\nPerforming " + str(k) + "-fold cross validation...\n----------")
    
    kf = KFold(n_splits = k, shuffle = True, random_state = 71)

    n = 1
    rmse_list = []
    r2_list = []
    
    if model_type == 'xgb':
        
        for train_index, valid_index in kf.split(x):
            
            print("\nBuilding and testing XGBoost model (iteration " +
                  str(n) + " of " + str(k) + ")...\n")
            
            xgb_train = XGBoostModel(x.iloc[train_index], y[train_index])
            
            model = xgb_train.train(tune, enqueue, device)
            
            xgb_test = XGBoostModel(x.iloc[valid_index], y[valid_index])
            
            y_pred = xgb_test.predict(model)
            
            rmse, r2 = rmse_and_r2(y[valid_index], y_pred)
            rmse_list.append(rmse)
            r2_list.append(r2)
            
            print("\nIteration " + str(n) + " complete.\n")
            
            n += 1
    
    elif model_type == 'rf':
        
        for train_index, valid_index in kf.split(x):
            
            print("\nBuilding and testing random forest model (iteration " +
                  str(n) + " of " + str(k) + ")...\n")
            
            rf = RandomForestRegressor(
                n_estimators = 500, random_state = 71, oob_score = True,
                n_jobs = -1)
            
            rf.fit(x.iloc[train_index].values, y[train_index])
            
            y_pred = rf.predict(x.iloc[valid_index].values)
            
            rmse, r2 = rmse_and_r2(y[valid_index], y_pred)
            rmse_list.append(rmse)
            r2_list.append(r2)
            
            print("\nIteration " + str(n) + " complete.\n")
            
            n += 1
    
    else:
        
        print("")
        raise ValueError(
            'Incorrect model type entered. Please use "xgb" or "rf".')
        print("")
    
    rmse_av = np.mean(rmse_list)
    r2_av = np.mean(r2_list)
        
    print("\n----------\nCross-validation complete.")
    print("\nAverage RMSE: " + str(rmse_av))
    print("Average R^2: " + str(r2_av))
    
    return rmse_av, r2_av

def reduce_features(df: pd.DataFrame, y_head: str, target = ''):
    
    '''
    df: a Pandas DataFrame containing numerical X and Y data, with headers
    y_head: str, the header of the column containing Y values (labels)
    target: int, the desired number of features; if left blank, the number of
        features will be reduced to 1/10th of the number of examples
    returns: out_df, a DataFrame with all but "target" features removed, where
        the remaining features are determined to be the most important for
        predicting the labels when building an SKLearn random forest model
    '''
    
    x = df.drop(y_head, axis = 1)
    y = np.array(df[y_head], dtype = np.float64)
    
    if type(target) == str:
        target = len(y)//10
    
    if len(df.columns) - 1 <= target:
        
        return df
    
    else:
        
        rf_train = RandomForestRegressor(n_estimators = 500, random_state = 0,
                                         oob_score = True, n_jobs = -1)
        
        print("\nTraining model with all features...")
    
        rf_train.fit(x.values, y)
        
        print("\nTraining complete.")
        print("\nCalculating feature contribution...")
    
        rf_pred, rf_bias, rf_contrib = ti.predict(rf_train, x.values)
    
        print("\nContribution calculation complete.")
        
        contrib_df = pd.DataFrame(
            rf_contrib, columns = x.columns, index = x.index)
        contrib_abs = np.sum(np.abs(rf_contrib), axis = 0)
        contrib_series = pd.Series(contrib_abs, index = contrib_df.columns)
        contrib_sorted = contrib_series.sort_values(ascending = False)
        contrib_list = list(contrib_sorted.index[0:target])
        contrib_list.append(y_head)
        
        out_df = df[df.columns.intersection(contrib_list)]
        
        return out_df

def simple_val(x_train, y_train, x_test, y_test, model_type = 'xgb',
               tune = True, enqueue = True, device = 'cuda'):
    
    '''
    x_train: 2-dimensional Pandas DataFrame with m columns of features and n
        rows of examples (all floats) for training
    y_train: 1-dimensional numpy array with n rows of numeric labels for
        training
    x_test: 2-dimensional Pandas DataFrame with m columns of features and n
        rows of examples (all floats) for post-training validation
    y_test: 1-dimensional numpy array with n rows of numeric labels for post-
        training validation
    model_type: "xgb" for an XGBoost model (default) or "rf" for SKLearn
        random forest model
    tune: True if you would like to do hyperparameter optimization with Optuna
        (default) (can be ignored for random forest)
    enqueue: True if you would like to seed Optuna optimization with
        default (or near-default where the default isn't compatible)
        parameter values (default: True) (can be ignored for random forest)
    device: 'cuda' (default) if the device will be run on a CUDA-enabled
        GPU, or 'cpu' if training will be run on a CPU (can be ignored for
        random forest)
    
    Performs training on training set and prediction with test set and reports
        RMSE and R^2 values.
    
    returns:
        - rmse: float, RMSE value from prediction run
        - r2: float, R^2 value from prediction run
    '''
    print("\nTraining and testing model using provided sets...\n----------")
    
    if model_type == 'xgb':
        
        print("\nBuilding and testing XGBoost model...\n")
        
        xgb_train = XGBoostModel(x_train, y_train)
        
        model = xgb_train.train(tune, enqueue, device)
        
        xgb_test = XGBoostModel(x_test, y_test)
        
        y_pred = xgb_test.predict(model)
    
    elif model_type == 'rf':
        
        print("\nBuilding and testing random forest model...\n")
        
        rf = RandomForestRegressor(
            n_estimators = 500, random_state = 71, oob_score = True,
            n_jobs = -1)
        
        rf.fit(x_train.values, y_train)
        
        y_pred = rf.predict(x_test.values)
    
    else:
        
        print("")
        raise ValueError(
            'Incorrect model type entered. Please use "xgb" or "rf".')
        print("")
    
    rmse, r2 = rmse_and_r2(y_test, y_pred)
    
    print("\n----------\nTraining and testing complete.")
    
    return rmse, r2
