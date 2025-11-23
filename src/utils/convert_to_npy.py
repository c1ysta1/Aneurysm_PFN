import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
def convert_data_to_npy():
    result_file = 'feature.txt'
    with open(result_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    feature_lines = [line.strip() for line in lines if line.startswith('- ')]
    features = [line[2:] for line in feature_lines]
    excel_file = 'data.xlsx'
    df = pd.read_excel(excel_file)
    actual_columns = set(df.columns)
    valid_features = [feature for feature in features if feature in actual_columns]
    if 'max' not in valid_features and 'max' in actual_columns:
        valid_features.append('max')
    X = df[valid_features]
    y = df['type']
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    features_file = 'data_features.npy'
    target_file = 'data_target.npy'
    np.save(features_file, X_imputed)
    np.save(target_file, y.values)
if __name__ == "__main__":
    convert_data_to_npy()