import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

def run_project_pipeline():
    data_path = "data/train.csv"
    
    if not os.path.exists(data_path):
        print(f"Error: Please place your downloaded dataset file at {data_path}")
        return

    print("Step 1: Loading the Kaggle Traffic Dataset...")
    df = pd.read_csv(data_path)
    
    # Sort chronological data to keep time series sequence correct
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df = df.sort_values(by=['Junction', 'DateTime']).reset_index(drop=True)
    
    print("Step 2: Processing Calendar & Time Features...")
    df['Hour'] = df['DateTime'].dt.hour
    df['DayOfWeek'] = df['DateTime'].dt.dayofweek
    df['Month'] = df['DateTime'].dt.month
    df['Year'] = df['DateTime'].dt.year
    df['Is_Weekend'] = (df['DayOfWeek'] >= 5).astype(int)
    
    # Map key regional holidays across the tracked years to isolate anomaly drops
    holidays = [
        "2015-12-25", "2016-01-26", "2016-08-15", "2016-10-02", "2016-12-25",
        "2017-01-26", "2017-08-15", "2017-10-02", "2017-12-25"
    ]
    holiday_dates = pd.to_datetime(holidays).date
    df['Is_Holiday'] = df['DateTime'].dt.date.isin(holiday_dates).astype(int)
    df['Non_Working_Day'] = ((df['Is_Weekend'] == 1) | (df['Is_Holiday'] == 1)).astype(int)
    
    print("Step 3: Creating Sequence Momentum Features (Lags & Rolling Metrics)...")
    # Shift traffic values by 1, 2, and 24 hours to capture recent baseline momentum
    df['Lag_1h'] = df.groupby('Junction')['Vehicles'].shift(1)
    df['Lag_2h'] = df.groupby('Junction')['Vehicles'].shift(2)
    df['Lag_24h'] = df.groupby('Junction')['Vehicles'].shift(24)
    
    # Rolling 3-hour mean to smooth out sudden sensor tracking noise
    df['Rolling_Mean_3h'] = df.groupby('Junction')['Vehicles'].transform(lambda x: x.shift(1).rolling(window=3).mean())
    
    # Drop empty rows created from generating the historical shifts
    df = df.dropna().reset_index(drop=True)
    
    # Declare the features we want our machine learning model to use
    features = [
        'Junction', 'Hour', 'DayOfWeek', 'Month', 'Year', 
        'Is_Weekend', 'Is_Holiday', 'Non_Working_Day',
        'Lag_1h', 'Lag_2h', 'Lag_24h', 'Rolling_Mean_3h'
    ]
    
    X = df[features]
    y = df['Vehicles']
    
    print("Step 4: Splitting Data Safely Using Chronological Splits...")
    # 80% Train, 20% Validation (No random shuffling to prevent data leakage)
    split_idx = int(len(df) * 0.8)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print("Step 5: Training LightGBM Forecaster model...")
    model = lgb.LGBMRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    print("Step 6: Calculating Performance Scores on Evaluation Set...")
    predictions = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae = mean_absolute_error(y_val, predictions)
    
    print("\n===============================")
    print("PROJECT METRICS RESULTS:")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"Mean Absolute Error (MAE):     {mae:.2f}")
    print("===============================\n")

if __name__ == "__main__":
    run_project_pipeline()