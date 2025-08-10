#  Training Guide for Beginners

##  How Much Data Do You Need?

### Start Small (Recommended for beginners):
- 50-100 images per condition
- 2-3 conditions to start
- Total: 100-300 images
- Training time: 10-30 minutes

### Good Results:
- 200-500 images per condition  
- 5-8 conditions
- Total: 1,000-2,500 images
- Training time: 30-60 minutes

### Excellent Results:
- 500+ images per condition
- All 10+ conditions
- Total: 5,000+ images
- Training time: 1-3 hours

##  How to Know When Training is Done:

### 1. Watch the Output:
```
Epoch 01/15 | Train loss 0.8500 acc 0.6500 | Val loss 0.7200 acc 0.7500
Epoch 02/15 | Train loss 0.7200 acc 0.7200 | Val loss 0.6800 acc 0.7800
Epoch 03/15 | Train loss 0.6500 acc 0.7800 | Val loss 0.6200 acc 0.8200
...
Epoch 15/15 | Train loss 0.3200 acc 0.9200 | Val loss 0.3500 acc 0.8900
```

### 2. Look for These Signs:
 **Good**: Validation accuracy > 80% (0.80)
 **Very Good**: Validation accuracy > 85% (0.85)  
 **Excellent**: Validation accuracy > 90% (0.90)

### 3. Early Stopping:
- Training stops automatically if no improvement for 5 epochs
- This prevents overfitting (memorizing instead of learning)

##  Quick Start Commands:

### Beginner (Small Dataset):
```powershell
python -m src.train --data_dir data --output_dir outputs --epochs 10 --batch_size 16
```

### Intermediate (Medium Dataset):
```powershell
python -m src.train --data_dir data --output_dir outputs --epochs 20 --batch_size 32
```

### Advanced (Large Dataset):
```powershell
python -m src.train --data_dir data --output_dir outputs --epochs 30 --batch_size 32
```

##  Understanding the Output:

### Loss (Lower is Better):
- Start: ~0.8-1.0
- Good: ~0.3-0.5
- Excellent: ~0.2-0.3

### Accuracy (Higher is Better):
- Start: ~60-70%
- Good: ~80-85%
- Excellent: ~85-95%

##  Warning Signs:

 **Overfitting**: Train accuracy much higher than validation accuracy
 **Underfitting**: Both accuracies are low and not improving
 **Poor Data**: Very low accuracy even after many epochs

##  Success Indicators:

 Validation accuracy > 80%
 Loss decreasing steadily
 No big gap between train and validation accuracy
 Model stops improving (early stopping kicks in)

##  Pro Tips:

1. **Start with 2-3 conditions** you have the most images for
2. **Use clear, consistent images** - quality matters more than quantity
3. **Balance your classes** - similar number of images per condition
4. **Monitor the output** - stop if accuracy plateaus
5. **Test with real images** - the best way to know if it works!
