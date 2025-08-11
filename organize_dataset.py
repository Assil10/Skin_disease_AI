import os
import json
import shutil
from pathlib import Path
import argparse

def organize_dataset(image_dir, metadata_dir, output_dir):
    """
    Organize images into condition folders based on metadata files.
    
    Args:
        image_dir: Directory containing image files
        metadata_dir: Directory containing metadata JSON files
        output_dir: Output directory (data/train/)
    """
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"]
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(image_dir).glob(f"*{ext}"))
        image_files.extend(Path(image_dir).glob(f"*{ext.upper()}"))
    
    print(f"Found {len(image_files)} image files")
    
    # Track statistics
    condition_counts = {}
    processed_count = 0
    error_count = 0
    
    for image_path in image_files:
        try:
            # Get image name without extension
            image_name = image_path.stem
            
            # Look for corresponding metadata file
            metadata_path = Path(metadata_dir) / f"{image_name}.json"
            
            if not metadata_path.exists():
                print(f"  No metadata found for {image_name}")
                error_count += 1
                continue
            
            # Read metadata
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            
            # Extract condition from metadata
            # Try different possible field names
            condition = None
            possible_fields = [
                "condition", "skin_condition", "diagnosis", "type", 
                "skin_type", "disease", "skin_disease", "label", "category"
            ]
            
            for field in possible_fields:
                if field in metadata:
                    condition = metadata[field]
                    break
            
            if condition is None:
                print(f"  No condition found in metadata for {image_name}")
                print(f"   Available fields: {list(metadata.keys())}")
                error_count += 1
                continue
            
            # Normalize condition name to match our folder names
            condition = normalize_condition_name(condition)
            
            if condition is None:
                print(f"  Unknown condition '{metadata.get('condition', 'N/A')}' for {image_name}")
                error_count += 1
                continue
            
            # Create condition folder
            condition_folder = Path(output_dir) / condition
            condition_folder.mkdir(exist_ok=True)
            
            # Copy image to condition folder
            destination = condition_folder / image_path.name
            shutil.copy2(image_path, destination)
            
            # Update statistics
            condition_counts[condition] = condition_counts.get(condition, 0) + 1
            processed_count += 1
            
            if processed_count % 100 == 0:
                print(f" Processed {processed_count} images...")
                
        except Exception as e:
            print(f" Error processing {image_path.name}: {e}")
            error_count += 1
    
    # Print summary
    print(f"\n Dataset organization complete!")
    print(f" Successfully processed: {processed_count} images")
    print(f" Errors: {error_count} images")
    print(f"\n Distribution by condition:")
    
    for condition, count in sorted(condition_counts.items()):
        print(f"   {condition}: {count} images")
    
    return condition_counts

def normalize_condition_name(condition):
    """
    Normalize condition names to match our folder structure.
    """
    condition = str(condition).lower().strip()
    
    # Mapping of common variations to our folder names
    condition_mapping = {
        # Acne variations
        "acne": "acne",
        "acne vulgaris": "acne",
        "pimples": "acne",
        "breakouts": "acne",
        "blackheads": "acne",
        "whiteheads": "acne",
        "papules": "acne",
        "pustules": "acne",
        "cysts": "acne",
        
        # Dryness variations
        "dryness": "dryness",
        "dry skin": "dryness",
        "xerosis": "dryness",
        "dehydrated": "dryness",
        "flaky": "dryness",
        "tight skin": "dryness",
        
        # Hyperpigmentation variations
        "hyperpigmentation": "hyperpigmentation",
        "dark spots": "hyperpigmentation",
        "melasma": "hyperpigmentation",
        "sun spots": "hyperpigmentation",
        "age spots": "hyperpigmentation",
        "post-inflammatory": "hyperpigmentation",
        "post inflammatory": "hyperpigmentation",
        
        # Wrinkles variations
        "wrinkles": "wrinkles_fine_lines",
        "fine lines": "wrinkles_fine_lines",
        "aging": "wrinkles_fine_lines",
        "anti-aging": "wrinkles_fine_lines",
        "collagen loss": "wrinkles_fine_lines",
        
        # Oily skin variations
        "oily skin": "oily_skin",
        "oily": "oily_skin",
        "seborrhea": "oily_skin",
        "excess oil": "oily_skin",
        "shiny skin": "oily_skin",
        "enlarged pores": "oily_skin",
        
        # Rosacea variations
        "rosacea": "rosacea",
        "redness": "rosacea",
        "flushing": "rosacea",
        "chronic redness": "rosacea",
        
        # Sun damage variations
        "sun damage": "sun_damage",
        "uv damage": "sun_damage",
        "sunburn": "sun_damage",
        "premature aging": "sun_damage",
        "photoaging": "sun_damage",
        
        # Eczema variations
        "eczema": "eczema",
        "atopic dermatitis": "eczema",
        "dermatitis": "eczema",
        "itchy": "eczema",
        "inflamed": "eczema",
        
        # Psoriasis variations
        "psoriasis": "psoriasis",
        "plaques": "psoriasis",
        "scaly": "psoriasis",
        "silvery": "psoriasis",
        
        # Dark circles variations
        "dark circles": "dark_circles_puffiness",
        "puffiness": "dark_circles_puffiness",
        "under eye": "dark_circles_puffiness",
        "eye bags": "dark_circles_puffiness",
        "eye circles": "dark_circles_puffiness",
        
        # Normal variations
        "normal": "normal",
        "healthy": "normal",
        "clear skin": "normal",
        "healthy skin": "normal"
    }
    
    return condition_mapping.get(condition, None)

def main():
    parser = argparse.ArgumentParser(description="Organize skin condition dataset")
    parser.add_argument("--images", required=True, help="Directory containing image files")
    parser.add_argument("--metadata", required=True, help="Directory containing metadata JSON files")
    parser.add_argument("--output", default="data/train", help="Output directory (default: data/train)")
    
    args = parser.parse_args()
    
    print(" Skin Condition Dataset Organizer")
    print("=" * 50)
    print(f" Images directory: {args.images}")
    print(f" Metadata directory: {args.metadata}")
    print(f" Output directory: {args.output}")
    print("=" * 50)
    
    # Check if directories exist
    if not Path(args.images).exists():
        print(f" Images directory not found: {args.images}")
        return
    
    if not Path(args.metadata).exists():
        print(f" Metadata directory not found: {args.metadata}")
        return
    
    # Organize the dataset
    condition_counts = organize_dataset(args.images, args.metadata, args.output)
    
    print(f"\n Ready for training!")
    print(f"Run: python -m src.train --data_dir data --output_dir outputs --epochs 15")

if __name__ == "__main__":
    main()
