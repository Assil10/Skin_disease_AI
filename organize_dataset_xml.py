import os
import xml.etree.ElementTree as ET
import shutil
from pathlib import Path
import argparse

def organize_dataset_xml(image_dir, output_dir):
    """
    Organize images into condition folders based on XML metadata files.
    
    Args:
        image_dir: Directory containing image and XML files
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
            
            # Look for corresponding XML file
            xml_path = Path(image_dir) / f"{image_name}.xml"
            
            if not xml_path.exists():
                print(f"  No XML metadata found for {image_name}")
                error_count += 1
                continue
            
            # Parse XML to get condition
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            # Find all object names (conditions)
            conditions = []
            for obj in root.findall('.//object'):
                name_elem = obj.find('name')
                if name_elem is not None and name_elem.text:
                    conditions.append(name_elem.text.strip())
            
            if not conditions:
                print(f"  No condition found in XML for {image_name}")
                error_count += 1
                continue
            
            # Use the first condition (most common case)
            condition = conditions[0]
            
            # Normalize condition name to match our folder names
            normalized_condition = normalize_condition_name(condition)
            
            if normalized_condition is None:
                print(f"  Unknown condition '{condition}' for {image_name}")
                error_count += 1
                continue
            
            # Create condition folder
            condition_folder = Path(output_dir) / normalized_condition
            condition_folder.mkdir(exist_ok=True)
            
            # Copy image to condition folder
            destination = condition_folder / image_path.name
            shutil.copy2(image_path, destination)
            
            # Update statistics
            condition_counts[normalized_condition] = condition_counts.get(normalized_condition, 0) + 1
            processed_count += 1
            
            if processed_count % 50 == 0:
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
        "dry-skin": "dryness",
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
        "oily-skin": "oily_skin",
        "oily": "oily_skin",
        "seborrhea": "oily_skin",
        "excess oil": "oily_skin",
        "shiny skin": "oily_skin",
        "enlarged pores": "oily_skin",
        
        # Rosacea variations
        "rosacea": "rosacea",
        "redness": "rosacea",
        "skin-redness": "rosacea",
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
    parser = argparse.ArgumentParser(description="Organize skin condition dataset from XML files")
    parser.add_argument("--input", default="train", help="Input directory containing images and XML files (default: train)")
    parser.add_argument("--output", default="data/train", help="Output directory (default: data/train)")
    
    args = parser.parse_args()
    
    print(" Skin Condition Dataset Organizer (XML)")
    print("=" * 50)
    print(f" Input directory: {args.input}")
    print(f" Output directory: {args.output}")
    print("=" * 50)
    
    # Check if directory exists
    if not Path(args.input).exists():
        print(f" Input directory not found: {args.input}")
        return
    
    # Organize the dataset
    condition_counts = organize_dataset_xml(args.input, args.output)
    
    print(f"\n Ready for training!")
    print(f"Run: python -m src.train --data_dir data --output_dir outputs --epochs 15")

if __name__ == "__main__":
    main()
