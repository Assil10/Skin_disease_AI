import pandas as pd

def fix_csv_format():
    """Fix the CSV format for our skin condition classifier."""
    try:
        # Load the original CSV
        df = pd.read_csv("products.csv")
        print(f" Loaded original CSV: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f" Original columns: {list(df.columns)}")
        
        # Create new dataframe with our required format
        new_df = pd.DataFrame()
        
        # Map columns correctly
        new_df["name"] = df["product_name"]
        new_df["type"] = df["product_type"]
        new_df["ingredients"] = df["clean_ingreds"]
        new_df["price"] = df["price"]
        new_df["url"] = df["product_url"]
        
        # Clean up the data
        # Remove any rows with missing essential data
        new_df = new_df.dropna(subset=["name", "type"])
        
        # Clean up product types to match our system
        type_mapping = {
            "Moisturiser": "moisturizer",
            "Cleanser": "cleanser", 
            "Serum": "serum",
            "Cream": "cream",
            "Gel": "gel",
            "Treatment": "treatment",
            "Eye Cream": "eye cream",
            "Oil": "oil",
            "Mask": "mask",
            "Balm": "balm",
            "Ointment": "ointment",
            "Shampoo": "shampoo",
            "Body Wash": "body wash"
        }
        
        new_df["type"] = new_df["type"].map(type_mapping).fillna(new_df["type"].str.lower())
        
        # Save the cleaned CSV
        output_file = "products_ready.csv"
        new_df.to_csv(output_file, index=False)
        
        print(f" Converted CSV saved: {output_file}")
        print(f" Final shape: {new_df.shape}")
        print(f" Final columns: {list(new_df.columns)}")
        
        # Show sample
        print(f"\n Sample of converted data:")
        print(new_df.head(3).to_string())
        
        # Show product type distribution
        print(f"\n Product type distribution:")
        type_counts = new_df["type"].value_counts()
        for product_type, count in type_counts.head(10).items():
            print(f"  {product_type}: {count} products")
        
        return True
        
    except Exception as e:
        print(f" Error: {e}")
        return False

if __name__ == "__main__":
    print(" Converting your Kaggle CSV to our format...")
    success = fix_csv_format()
    
    if success:
        print(f"\n Your CSV is ready to use!")
        print(f" File: products_ready.csv")
        print(f"\n Next steps:")
        print(f"1. Create your data folders (see DATA_STRUCTURE_GUIDE.md)")
        print(f"2. Train your model: python -m src.train --data_dir data --output_dir outputs")
        print(f"3. Test with products: python -m src.inference --checkpoint outputs\\best_model.pth --labels outputs\\labels.json --image_path test.jpg --products_csv products_ready.csv")
    else:
        print(f"\n Conversion failed. Please check your CSV format.")
