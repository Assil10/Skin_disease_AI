# Data Structure Guide for Your 10+ Skin Conditions

## Create these folders for your training data:

data/
 train/
    acne/                    # Blackheads, whiteheads, papules, pustules, cysts
    dryness/                 # Flaky, tight, rough skin
    hyperpigmentation/       # Dark spots, melasma, post-inflammatory marks
    wrinkles_fine_lines/     # Fine lines, wrinkles, aging signs
    oily_skin/               # Shiny skin, enlarged pores, excess sebum
    rosacea/                 # Redness, flushing, bumps
    sun_damage/              # Uneven tone, sunburn, premature aging
    eczema/                  # Itchy, inflamed, red patches
    psoriasis/               # Thick, scaly, silvery plaques
    dark_circles_puffiness/  # Under-eye discoloration, swelling
    seborrheic_dermatitis/   # Scaling, dandruff-like patches
    melasma/                 # Pregnancy mask, hormonal darkening
    normal/                  # Healthy, clear skin
 val/                         # Optional validation set (same structure)

## Image Guidelines:
- Use clear, well-lit photos
- Focus on the affected area
- Include various angles and severities
- Aim for 200+ images per condition minimum
- Remove identifiable features when needed
- Use consistent image formats (JPG/PNG)

## Your Products CSV should have:
name,type,ingredients,price,url
Acne Treatment Gel,serum,"Salicylic acid 2%, Niacinamide",$25.99,https://...
Rich Moisturizer,moisturizer,"Hyaluronic acid, Ceramides",$18.50,https://...
Brightening Serum,serum,"Vitamin C, Azelaic acid",$32.00,https://...
Anti-Aging Cream,cream,"Retinol, Peptides, Vitamin C",$45.00,https://...
Oil Control Gel,gel,"Niacinamide, Zinc PCA",$22.99,https://...
Redness Relief Cream,cream,"Azelaic acid, Centella asiatica",$28.50,https://...
Sun Repair Serum,serum,"Vitamin C, Vitamin E, Peptides",$35.00,https://...
Barrier Repair Cream,cream,"Ceramides, Cholesterol, Fatty acids",$24.99,https://...
Scaling Treatment,treatment,"Salicylic acid, Urea",$19.99,https://...
Eye Brightening Gel,eye cream,"Caffeine, Vitamin K, Peptides",$26.50,https://...
Gentle Cleanser,cleanser,"Glycerin, Aloe vera",$15.99,https://...
Bath Oil,oil,"Jojoba oil, Vitamin E",$12.99,https://...
Body Wash,body wash,"Tea tree oil, Salicylic acid",$8.99,https://...
