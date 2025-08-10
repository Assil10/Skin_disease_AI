import pandas as pd
import sys

def convert_csv_format(input_path, output_path, column_mapping=None):
    """Convert Kaggle CSV to our required format."""
    try:
        # Load the original CSV
        df = pd.read_csv(input_path)
        print(f" Loaded: {input_path}")
        print(f" Original shape: {df.shape}")
        print(f" Original columns: {list(df.columns)}")
        
        # If no mapping provided, try to auto-detect
        if column_mapping is None:
            column_mapping = auto_detect_mapping(df)
        
        # Create new dataframe with our required columns
        new_df = pd.DataFrame()
        
        # Map columns based on the mapping
        for our_col, kaggle_col in column_mapping.items():
            if kaggle_col in df.columns:
                new_df[our_col] = df[kaggle_col]
                print(f" Mapped {kaggle_col}  {our_col}")
            else:
                print(f"  Column {kaggle_col} not found, using empty values")
                new_df[our_col] = ""
        
        # Save the converted CSV
        new_df.to_csv(output_path, index=False)
        print(f" Saved converted CSV: {output_path}")
        print(f" New shape: {new_df.shape}")
        print(f" New columns: {list(new_df.columns)}")
        
        # Show sample
        print(f"\n Sample of converted data:")
        print(new_df.head(3).to_string())
        
        return True
        
    except Exception as e:
        print(f" Error: {e}")
        return False

def auto_detect_mapping(df):
    """Try to automatically detect column mapping."""
    mapping = {}
    columns_lower = [col.lower() for col in df.columns]
    
    # Common variations for each required column
    name_variants = ["name", "product_name", "product", "title", "product name"]
    type_variants = ["type", "category", "product_type", "product type", "form"]
    ingredients_variants = ["ingredients", "ingredient", "ingredient_list", "ingredient list"]
    price_variants = ["price", "cost", "amount", "value"]
    url_variants = ["url", "link", "website", "product_url", "product url"]
    
    # Try to find matches
    for variant in name_variants:
        if variant in columns_lower:
            mapping["name"] = df.columns[columns_lower.index(variant)]
            break
    
    for variant in type_variants:
        if variant in columns_lower:
            mapping["type"] = df.columns[columns_lower.index(variant)]
            break
    
    for variant in ingredients_variants:
        if variant in columns_lower:
            mapping["ingredients"] = df.columns[columns_lower.index(variant)]
            break
    
    for variant in price_variants:
        if variant in columns_lower:
            mapping["price"] = df.columns[columns_lower.index(variant)]
            break
    
    for variant in url_variants:
        if variant in columns_lower:
            mapping["url"] = df.columns[columns_lower.index(variant)]
            break
    
    return mapping

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python convert_csv.py input.csv [output.csv]")
        print("Example: python convert_csv.py kaggle_products.csv products.csv")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else "products.csv"
    
    print(" Converting CSV format...")
    success = convert_csv_format(input_file, output_file)
    
    if success:
        print(f"\n Conversion complete! Your CSV is ready to use.")
        print(f" File: {output_file}")
        print(f"\n Next steps:")
        print(f"1. Train your model: python -m src.train --data_dir data --output_dir outputs")
        print(f"2. Test with products: python -m src.inference --checkpoint outputs\\best_model.pth --labels outputs\\labels.json --image_path test.jpg --products_csv {output_file}")
    else:
        print(f"\n Conversion failed. Please check your CSV format.")
