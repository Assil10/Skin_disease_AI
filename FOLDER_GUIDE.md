#  Your Data Folders Are Ready!

##  Created Folders:
data/train/
 acne/                    # Put acne images here
 dryness/                 # Put dry skin images here  
 hyperpigmentation/       # Put dark spots images here
 wrinkles_fine_lines/     # Put aging images here
 oily_skin/               # Put oily skin images here
 rosacea/                 # Put redness images here
 sun_damage/              # Put sun damage images here
 eczema/                  # Put eczema images here
 psoriasis/               # Put psoriasis images here
 dark_circles_puffiness/  # Put under-eye images here
 normal/                  # Put healthy skin images here

##  Image Guidelines:
- Use clear, well-lit photos
- Focus on the affected area
- Include various angles and severities
- Aim for 200+ images per condition minimum
- Use JPG or PNG format
- Remove identifiable features when needed

##  Next Steps:
1. Add your skin condition images to each folder
2. Train your model: python -m src.train --data_dir data --output_dir outputs
3. Test with products: python -m src.inference --checkpoint outputs\best_model.pth --labels outputs\labels.json --image_path test.jpg --products_csv products_ready.csv

##  Tips:
- Start with the conditions you have the most images for
- You can train with just a few conditions initially
- The system will automatically adapt to whatever folders you use
