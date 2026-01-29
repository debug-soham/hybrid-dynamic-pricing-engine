import os
import sys
from pathlib import Path

# Add project root to sys.path to support running the script directly
root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

from src.dataset import generate_synthetic_data
from src.preprocessing import build_pricing_pipeline

def train_and_evaluate():
    # 1. Load or generate data
    data_path = os.path.join(root_dir, "data", "synthetic_listings.csv")
    if not os.path.exists(data_path):
        print("Dataset not found. Generating synthetic dataset...")
        df = generate_synthetic_data(num_samples=1200, random_seed=42)
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        print(f"Loading existing dataset from {data_path}...")
        df = pd.read_csv(data_path)
        
    print(f"Dataset shape: {df.shape}")
    
    # 2. Split features and target
    X = df.drop(columns=['price'])
    y = df['price']
    
    # 3. Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    # 4. Instantiate pipeline
    pipeline = build_pricing_pipeline()
    
    # 5. Fit pipeline
    print("Fitting unified ML pipeline on training set (this includes TF-IDF & LightGBM)...")
    pipeline.fit(X_train, y_train)
    print("Model fitting completed.")
    
    # 6. Predict on test set
    y_pred = pipeline.predict(X_test)
    
    # 7. Evaluate
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = mean_absolute_percentage_error(y_test, y_pred)
    
    print("\n" + "="*40)
    print("MODEL EVALUATION METRICS")
    print("="*40)
    print(f"Mean Absolute Error (MAE):       ${mae:.2f}")
    print(f"Root Mean Squared Error (RMSE):  ${rmse:.2f}")
    print(f"Mean Absolute Percentage (MAPE): {mape*100:.2f}%")
    print("="*40 + "\n")
    
    # 8. Save model
    models_dir = os.path.join(root_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "pricing_pipeline.joblib")
    print(f"Saving serialized pipeline to {model_path}...")
    joblib.dump(pipeline, model_path)
    print("Model serialized successfully.")

if __name__ == "__main__":
    train_and_evaluate()
