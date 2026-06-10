# src/preprocess.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def process_features_and_split():
    print("\n⚙️ [STAGE 2] Starting the Preprocessing & Feature Engineering Engine...")
    
    # 1. Load the clean data extracted from the SQL stage
    try:
        df = pd.read_csv("data/processed/cleaned_mobility_data.csv")
    except FileNotFoundError:
        print("❌ ERROR: 'cleaned_mobility_data.csv' not found. Please run src/sql_loader.py first!")
        return

    print(f"📊 Loaded {len(df)} rows for feature engineering.")
    
    # 2. Cyclic Coordinate Transformations for Deep Learning
    # This transforms time fields into trigonometric coordinates so the neural network understands day/night cycles
    df['hour_sin'] = np.sin(2 * np.pi * df['pickup_hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['pickup_hour'] / 24.0)
    df['day_sin'] = np.sin(2 * np.pi * df['pickup_day_of_week'] / 7.0)
    df['day_cos'] = np.cos(2 * np.pi * df['pickup_day_of_week'] / 7.0)
    
    # 3. Create a High Demand Flag target variable (Top 20% busiest hour-zone combinations)
    demand_counts = df.groupby(['PULocationID', 'pickup_hour']).size().reset_index(name='count')
    threshold = demand_counts['count'].quantile(0.80)
    demand_counts['high_demand'] = (demand_counts['count'] > threshold).astype(int)
    
    df = df.merge(demand_counts[['PULocationID', 'pickup_hour', 'high_demand']], on=['PULocationID', 'pickup_hour'], how='left')
    df['high_demand'] = df['high_demand'].fillna(0).astype(int)
    
    # 4. Isolate Feature Vectors for our Deep Learning inputs
    features = ['passenger_count', 'trip_distance', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos']
    X = df[features].values
    y_reg = df['fare_amount'].values
    y_clf = df['high_demand'].values
    
    # 5. Professional Chronological Validation Split (80% Train, 20% Test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train_reg, y_test_reg = y_reg[:split_idx], y_reg[split_idx:]
    y_train_clf, y_test_clf = y_clf[:split_idx], y_clf[split_idx:]
        
    # 6. Scale features to mean = 0 and variance = 1 for stable Neural Network weights
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 7. Save processed matrices as binary files for instant deep learning training
    np.save("data/processed/X_train.npy", X_train)
    np.save("data/processed/X_test.npy", X_test)
    np.save("data/processed/y_train_reg.npy", y_train_reg)
    np.save("data/processed/y_test_reg.npy", y_test_reg)
    np.save("data/processed/y_train_clf.npy", y_train_clf)
    np.save("data/processed/y_test_clf.npy", y_test_clf)
    
    print(f"✅ Stage 2 complete! Features scaled and saved successfully.")
    print(f"📈 Training Set: {X_train.shape[0]} rows | Test Set: {X_test.shape[0]} rows\n")

# This trigger forces Python to run the function when called directly from the command line
if __name__ == '__main__':
    process_features_and_split()