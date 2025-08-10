import pandas as pd
from typing import Dict, List, Optional


def load_products_csv(csv_path: str) -> Dict[str, List[Dict[str, str]]]:
    """Load products CSV and group by product type (moisturizer, cleanser, etc.)."""
    if not csv_path or not pd.io.common.file_exists(csv_path):
        return {}
    
    try:
        df = pd.read_csv(csv_path)
        # Normalize column names to lowercase
        df.columns = df.columns.str.lower()
        
        # Expected columns: name, type, ingredients, price, url
        required_cols = ["name", "type"]
        if not all(col in df.columns for col in required_cols):
            print(f"Warning: CSV missing required columns. Found: {list(df.columns)}")
            print(f"Expected: name, type, ingredients, price, url")
            return {}
        
        # Store all products in a flat list, grouped by product type
        products_by_type = {}
        for _, row in df.iterrows():
            product_type = str(row.get("type", "")).lower()
            if product_type not in products_by_type:
                products_by_type[product_type] = []
            
            product = {
                "product_name": str(row.get("name", "")),
                "type": str(row.get("type", "")),
                "ingredients": str(row.get("ingredients", "")),
                "price": str(row.get("price", "")),
                "url": str(row.get("url", ""))
            }
            # Add any extra columns
            for col in row.index:
                if col not in ["name", "type", "ingredients", "price", "url"]:
                    product[col] = str(row[col])
            products_by_type[product_type].append(product)
        
        print(f"Loaded {len(products_by_type)} product types with {sum(len(p) for p in products_by_type.values())} total products")
        return products_by_type
        
    except Exception as e:
        print(f"Error loading products CSV: {e}")
        return {}


def get_products_for_condition(products_by_type: Dict[str, List[Dict[str, str]]], 
                             condition: str, 
                             max_items: int = 3) -> List[Dict[str, str]]:
    """Get products for a specific condition based on ingredients and product type."""
    condition_lower = condition.lower()
    
    # Define condition-specific ingredient keywords and preferred product types
    condition_ingredients = {
        "acne": {
            "ingredients": ["salicylic acid", "benzoyl peroxide", "niacinamide", "adapalene", "azelaic acid", "retinol"],
            "preferred_types": ["cleanser", "serum", "treatment", "gel", "cream"]
        },
        "dryness": {
            "ingredients": ["hyaluronic acid", "ceramides", "glycerin", "squalane", "shea butter", "petrolatum", "jojoba oil"],
            "preferred_types": ["moisturizer", "cream", "oil", "serum", "balm"]
        },
        "hyperpigmentation": {
            "ingredients": ["vitamin c", "azelaic acid", "niacinamide", "retinoids", "arbutin", "kojic acid", "tranexamic acid"],
            "preferred_types": ["serum", "cream", "treatment", "moisturizer"]
        },
        "wrinkles_fine_lines": {
            "ingredients": ["retinoids", "peptides", "vitamin c", "hyaluronic acid", "niacinamide", "coq10", "collagen"],
            "preferred_types": ["serum", "cream", "treatment", "moisturizer"]
        },
        "oily_skin": {
            "ingredients": ["niacinamide", "salicylic acid", "zinc pca", "tea tree oil", "kaolin clay", "charcoal"],
            "preferred_types": ["cleanser", "serum", "gel", "moisturizer", "mask"]
        },
        "rosacea": {
            "ingredients": ["azelaic acid", "niacinamide", "allantoin", "panthenol", "centella asiatica", "aloe"],
            "preferred_types": ["cream", "serum", "moisturizer", "treatment"]
        },
        "sun_damage": {
            "ingredients": ["vitamin c", "vitamin e", "peptides", "niacinamide", "retinoids", "coq10", "antioxidants"],
            "preferred_types": ["serum", "cream", "treatment", "moisturizer"]
        },
        "eczema": {
            "ingredients": ["ceramides", "cholesterol", "fatty acids", "colloidal oatmeal", "glycerin", "petrolatum"],
            "preferred_types": ["cream", "balm", "moisturizer", "oil"]
        },
        "psoriasis": {
            "ingredients": ["salicylic acid", "urea", "coal tar", "vitamin d", "retinoids"],
            "preferred_types": ["cream", "treatment", "moisturizer", "ointment"]
        },
        "dark_circles_puffiness": {
            "ingredients": ["caffeine", "vitamin k", "retinoids", "peptides", "hyaluronic acid", "niacinamide"],
            "preferred_types": ["eye cream", "serum", "gel", "treatment"]
        },
        "seborrheic_dermatitis": {
            "ingredients": ["zinc pyrithione", "ketoconazole", "selenium sulfide", "salicylic acid", "tea tree oil"],
            "preferred_types": ["cleanser", "treatment", "cream", "shampoo"]
        },
        "melasma": {
            "ingredients": ["niacinamide", "azelaic acid", "retinoids", "tranexamic acid", "vitamin c"],
            "preferred_types": ["serum", "cream", "treatment", "moisturizer"]
        },
        "normal": {
            "ingredients": ["glycerin", "hyaluronic acid", "ceramides", "vitamin c", "niacinamide"],
            "preferred_types": ["moisturizer", "serum", "cleanser", "cream"]
        }
    }
    
    if condition_lower not in condition_ingredients:
        return []
    
    target_ingredients = condition_ingredients[condition_lower]["ingredients"]
    preferred_types = condition_ingredients[condition_lower]["preferred_types"]
    
    # Score and rank products
    scored_products = []
    for product_type, products in products_by_type.items():
        for product in products:
            score = 0
            ingredients_lower = product.get("ingredients", "").lower()
            
            # Score based on ingredient matches
            for ingredient in target_ingredients:
                if ingredient in ingredients_lower:
                    score += 2
            
            # Bonus for preferred product types
            if product_type.lower() in preferred_types:
                score += 1
            
            if score > 0:
                scored_products.append((score, product))
    
    # Sort by score (highest first) and return top products
    scored_products.sort(key=lambda x: x[0], reverse=True)
    return [product for _, product in scored_products[:max_items]]
