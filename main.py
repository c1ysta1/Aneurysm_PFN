import numpy as np
import pandas as pd
import torch
import os
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from src.models.hybrid_model import AneurysmPFNModel
def load_and_preprocess_data(file_path='data.xlsx', feature_file='feature.txt'):
    features = []
    if os.path.exists(feature_file):
        with open(feature_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('- '):
                    features.append(line.strip()[2:])
    df = pd.read_excel(file_path)
    actual_columns = set(df.columns)
    valid_features = [feature for feature in features if feature in actual_columns]
    if not valid_features or len(features) == 0:
        target_candidates = ['type', 'target', 'label', 'class', 'y']
        target_col = None
        for col in target_candidates:
            if col in actual_columns:
                target_col = col
                break
        
        valid_features = [col for col in df.columns if col != target_col]
        print(f"Using all available features {len(valid_features)} ")
   # Extract Features and Targets
    X = df[valid_features].values
    
    # Determine Target Column
    target_col = None
    for col in ['type', 'target', 'label', 'class', 'y']:
        if col in df.columns:
            target_col = col
            break
    
    if target_col is None:
        print("Error: Target column not found")
        return None, None
    
    y = df[target_col].values
    
    # Data Preprocessing
    print("Preprocessing data...")  
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    print(f"Number of features: {X_scaled.shape[1]}")
    print(f"Number of samples: {X_scaled.shape[0]}")
    print(f"Class distribution: {np.bincount(y.astype(int))}")
    
    return X_scaled, y

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    X, y = load_and_preprocess_data()
    if X is None or y is None:
        print("Data loading failed, program terminated")
        return
    
    print("\nSplitting data into training and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    print(f"Class distribution in training set: {np.bincount(y_train.astype(int))}")
    print(f"Class distribution in test set: {np.bincount(y_test.astype(int))}")
    hybrid_model = AneurysmPFNModel(
        tabpfn_weight_base=0.6,
        mlp_weight_base=0.4,
        n_features=min(20, X.shape[1]),
        test_size=0.2,
        random_state=42
    )
    # Train the model
    hybrid_model.fit(X_train, y_train)
    # Predict and evaluate
    y_pred = hybrid_model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    print(f"Test set accuracy: {accuracy:.4f}")
if __name__ == "__main__":
    main()