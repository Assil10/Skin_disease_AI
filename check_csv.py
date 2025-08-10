import pandas as pd
import sys

def check_csv_format(csv_path):
    """Check and display CSV format to help with mapping."""
    try:
        df = pd.read_csv(csv_path)
        print(f" CSV loaded successfully: {csv_path}")
        print(f" Shape: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f" Columns found: {list(df.columns)}")
        print("\n First 3 rows:")
        print(df.head(3).to_string())
        
        print(f"\n Column data types:")
        for col in df.columns:
            print(f"  {col}: {df[col].dtype}")
        
        print(f"\n Sample values from each column:")
        for col in df.columns:
            sample_values = df[col].dropna().head(3).tolist()
            print(f"  {col}: {sample_values}")
            
    except Exception as e:
        print(f" Error reading CSV: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        check_csv_format(csv_path)
    else:
        print("Usage: python check_csv.py your_file.csv")
        print("Please provide the path to your CSV file")
