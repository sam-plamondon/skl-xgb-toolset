# Copyright (c) 2024-2026 Samuel Plamondon

from xgb_utils import reduce_features
import numpy as np
import pandas as pd

csv_x_y = input("\nPlease enter the filename for the CSV file containing " +
                "the data (with extension): ")
y_head = input('\nPlease enter the header of the column in the above file ' +
               'containing the Y data: ')
csv_out = input("\nPlease enter the filename for the CSV file where the " +
                "data with reduced features will be saved: ")
target_str = input(
    "\nPlease enter the number of desired remaining features (or hit Enter " +
    "for 1/10th the number of examples): ")
if target_str == '':
    target = target_str
else:
    target = int(target_str)

df = pd.read_csv(csv_x_y, dtype = np.float64)

out_df = reduce_features(df, y_head, target)

out_df.to_csv(csv_out, index = False)

print("\nDataset with reduced number of features written to file.")
