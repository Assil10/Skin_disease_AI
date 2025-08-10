#  How Data Splitting Works (Automatic)

## Your Data Structure:
data/train/
 acne/           # 100 images
 dryness/        # 100 images  
 normal/         # 100 images
 ...

## What the System Does Automatically:

### Step 1: Split Data
- Training Set (90%): 90 acne + 90 dryness + 90 normal = 270 images
- Validation Set (10%): 10 acne + 10 dryness + 10 normal = 30 images

### Step 2: Train Each Epoch
- Model learns from training set (270 images)
- Model tests on validation set (30 images)
- Shows both results together

### Step 3: Repeat
- Next epoch: Same split, different order
- Model gets better each time
- You see progress automatically

## You Don't Need to:
 Manually split data
 Train separately  
 Calculate accuracies
 Monitor validation manually

## You Just Need to:
 Put images in folders
 Run one command
 Watch the output
 Stop when accuracy is good
