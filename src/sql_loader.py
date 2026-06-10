# src/sql_loader.py
import duckdb
import os
import glob

def load_and_clean_taxi_data():
    print("\n🚀 [STEP 1] Starting the Smart SQL Loader Engine...")
    
    # 1. Automatically scan both possible locations for your files
    path_options = [
        "data/raw/yellow_tripdata_2025-*.parquet",  # Check inside data/raw/
        "yellow_tripdata_2025-*.parquet"             # Check inside main folder
    ]
    
    chosen_pattern = None
    for pattern in path_options:
        matched_files = glob.glob(pattern)
        if len(matched_files) > 0:
            chosen_pattern = pattern
            print(f"📌 Success! Found {len(matched_files)} Parquet files matching pattern: '{pattern}'")
            break
            
    # If no files are found anywhere, print a clear warning
    if chosen_pattern is None:
        print("❌ ERROR: Could not find any Parquet files anywhere!")
        print("Please make sure your files are named exactly like: 'yellow_tripdata_2025-01.parquet'")
        print(f"Current working directory is: {os.getcwd()}")
        return None

    print(f"🧹 Processing and cleaning rows using DuckDB analytics engine...")
    con = duckdb.connect(database=':memory:')
    
    # SQL query that cleans data and takes a 100k sample so your laptop runs it fast without crashing
    query = f"""
        SELECT 
            VendorID,
            tpep_pickup_datetime,
            tpep_dropoff_datetime,
            passenger_count,
            trip_distance,
            PULocationID,
            DOLocationID,
            fare_amount,
            total_amount,
            EXTRACT(HOUR FROM tpep_pickup_datetime) AS pickup_hour,
            EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime) AS pickup_day_of_week,
            EXTRACT(MONTH FROM tpep_pickup_datetime) AS pickup_month
        FROM read_parquet('{chosen_pattern}')
        WHERE 
            trip_distance BETWEEN 0.1 AND 50.0
            AND passenger_count BETWEEN 1 AND 6
            AND fare_amount BETWEEN 2.50 AND 150.00
        USING SAMPLE 100000 ROWS;
    """
    
    df = con.execute(query).df()
    
    # Create the processed folder and save the clean data table
    os.makedirs("data/processed", exist_ok=True)
    output_csv = "data/processed/cleaned_mobility_data.csv"
    df.to_csv(output_csv, index=False)
    
    print(f"📊 SQL cleaning complete! Successfully extracted {df.shape[0]} clean rows.")
    print(f"💾 Cleaned dataset exported safely to: {output_csv}\n")
    return df

# 🛑 THE TRIGGER: This forces Python to run the function when you call the file
if __name__ == "__main__":
    load_and_clean_taxi_data()