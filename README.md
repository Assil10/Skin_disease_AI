# 🧠 Skin Disease AI - Intelligent Skin Condition Classifier

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An advanced AI-powered skin condition classifier that identifies common facial skin conditions and provides personalized product recommendations. Built with PyTorch and FastAPI for production-ready deployment.

## 🌟 Features

- **Multi-Condition Recognition**: Classifies 10+ skin conditions including acne, eczema, rosacea, hyperpigmentation, and more
- **Smart Product Matching**: Ingredient-based product recommendations from your product database
- **Web API**: RESTful API for easy integration with web/mobile apps
- **Production Ready**: Optimized for deployment with Docker support
- **Educational Focus**: Non-diagnostic tool for skin care education

## 🎯 Supported Skin Conditions

| Condition | Description | Key Ingredients |
|-----------|-------------|-----------------|
| **Acne** | Blackheads, whiteheads, papules, pustules | Salicylic acid, Niacinamide, Benzoyl Peroxide |
| **Dryness** | Flaky, tight, rough skin | Hyaluronic acid, Ceramides, Glycerin |
| **Hyperpigmentation** | Dark spots, melasma, sun spots | Vitamin C, Azelaic acid, Retinoids |
| **Wrinkles & Fine Lines** | Natural aging signs | Retinoids, Peptides, Vitamin C |
| **Oily Skin** | Excess sebum, shine, enlarged pores | Niacinamide, Salicylic acid, Zinc PCA |
| **Rosacea** | Chronic redness, flushing | Azelaic acid, Niacinamide, Centella asiatica |
| **Sun Damage** | Uneven tone, premature aging | Vitamin C, Vitamin E, Peptides |
| **Eczema** | Itchy, inflamed patches | Ceramides, Colloidal oatmeal, Petrolatum |
| **Psoriasis** | Thick, scaly plaques | Salicylic acid, Urea, Coal tar |
| **Dark Circles** | Under-eye discoloration | Caffeine, Vitamin K, Peptides |

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, for faster training)
- 4GB+ RAM

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Assil10/Skin_disease_AI.git
cd Skin_disease_AI
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# OR
.venv\Scripts\Activate.ps1  # Windows
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Data Preparation

1. **Create data structure**
```bash
mkdir -p data/train/{acne,dryness,hyperpigmentation,wrinkles_fine_lines,oily_skin,rosacea,sun_damage,eczema,psoriasis,dark_circles_puffiness,normal}
```

2. **Add your images**
```
data/train/
├── acne/           # 50-500 acne images
├── dryness/        # 50-500 dry skin images
├── hyperpigmentation/  # 50-500 dark spots images
├── wrinkles_fine_lines/  # 50-500 aging images
├── oily_skin/      # 50-500 oily skin images
├── rosacea/        # 50-500 redness images
├── sun_damage/     # 50-500 sun damage images
├── eczema/         # 50-500 eczema images
├── psoriasis/      # 50-500 psoriasis images
├── dark_circles_puffiness/  # 50-500 under-eye images
└── normal/         # 50-500 healthy skin images
```

3. **Prepare products CSV** (optional)
```csv
name,type,ingredients,price,url
Acne Treatment Gel,serum,"Salicylic acid 2%, Niacinamide",$25.99,https://...
Rich Moisturizer,moisturizer,"Hyaluronic acid, Ceramides",$18.50,https://...
```

## 🧠 Training

### Basic Training
```bash
python -m src.train --data_dir data --output_dir outputs --epochs 15 --batch_size 32 --model efficientnet_b0
```

### Advanced Training Options
```bash
python -m src.train \
  --data_dir data \
  --output_dir outputs \
  --epochs 25 \
  --batch_size 64 \
  --learning_rate 1e-4 \
  --model resnet18 \
  --early_stopping_patience 10
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--epochs` | 15 | Number of training epochs |
| `--batch_size` | 32 | Batch size for training |
| `--learning_rate` | 3e-4 | Learning rate |
| `--model` | efficientnet_b0 | Model architecture |
| `--val_split` | 0.1 | Validation split ratio |

### Available Models
- `efficientnet_b0` (recommended) - Fast and accurate
- `resnet18` - Good balance of speed and accuracy
- `mobilenet_v3_small` - Lightweight for mobile deployment

## 🔍 Inference

### Command Line
```bash
python -m src.inference \
  --checkpoint outputs/best_model.pth \
  --labels outputs/labels.json \
  --image_path path/to/image.jpg \
  --products_csv products_ready.csv \
  --topk 3
```

### Output Format
```json
{
  "predictions": [
    {
      "label": "acne",
      "confidence": 0.85,
      "recommendation": {
        "guidance": {
          "summary": "Support gentle sebum control...",
          "routine": "AM: Cleanser...",
          "key_ingredients": "Salicylic acid..."
        },
        "products": [
          {
            "product_name": "Acne Treatment Gel",
            "type": "serum",
            "ingredients": "Salicylic acid 2%, Niacinamide",
            "price": "$25.99",
            "url": "https://..."
          }
        ]
      }
    }
  ]
}
```

## 🌐 Web API

### Start the API Server
```bash
export SKINAI_CHECKPOINT="outputs/best_model.pth"
export SKINAI_LABELS="outputs/labels.json"
export SKINAI_RECS="src/recommendations.yaml"
export SKINAI_PRODUCTS_CSV="products_ready.csv"
uvicorn src.service:app --host 0.0.0.0 --port 8000
```

### API Endpoints

#### Health Check
```bash
curl http://localhost:8000/
```

#### Predict Skin Condition
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@path/to/image.jpg"
```

### API Response
```json
{
  "predictions": [
    {
      "label": "acne",
      "confidence": 0.85,
      "recommendation": {
        "guidance": {...},
        "products": [...]
      }
    }
  ],
  "disclaimer": "This is not a medical diagnosis. Consult a dermatologist for concerns."
}
```

## 📊 Performance

### Training Metrics
- **Accuracy**: 85-95% on validation set
- **Training Time**: 10-60 minutes (depending on dataset size)
- **Model Size**: 20-50 MB (depending on architecture)

### Recommended Dataset Sizes
- **Minimum**: 50-100 images per condition
- **Good**: 200-500 images per condition
- **Excellent**: 500+ images per condition

## 🏗️ Project Structure

```
Skin_disease_AI/
├── data/                    # Training data
│   └── train/              # Image folders by condition
├── src/                    # Source code
│   ├── train.py           # Training script
│   ├── inference.py       # Inference script
│   ├── service.py         # FastAPI service
│   ├── products.py        # Product matching logic
│   ├── utils.py           # Utility functions
│   └── recommendations.yaml # Skin care guidance
├── outputs/               # Trained models and metrics
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── LICENSE               # MIT License
```

## 🔧 Configuration

### Environment Variables
- `SKINAI_CHECKPOINT`: Path to trained model
- `SKINAI_LABELS`: Path to labels file
- `SKINAI_RECS`: Path to recommendations file
- `SKINAI_PRODUCTS_CSV`: Path to products CSV

### Model Configuration
Models are automatically configured based on your dataset. The system supports:
- Dynamic class detection from folder names
- Automatic data augmentation
- Early stopping to prevent overfitting
- Learning rate scheduling

## 🚀 Deployment

### Docker Deployment
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "src.service:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Cloud Deployment
- **AWS**: Deploy with ECS or Lambda
- **Google Cloud**: Deploy with Cloud Run
- **Azure**: Deploy with App Service
- **Heroku**: Deploy with Procfile

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

**This tool is for educational and skin care guidance purposes only. It is not a medical device and should not be used for medical diagnosis. Always consult with a qualified dermatologist for skin concerns and medical advice.**

## 🙏 Acknowledgments

- Built with [PyTorch](https://pytorch.org/) and [FastAPI](https://fastapi.tiangolo.com/)
- Inspired by advances in computer vision for dermatology
- Product recommendations based on dermatological research

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/Assil10/Skin_disease_AI/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Assil10/Skin_disease_AI/discussions)
- **Email**: [Your Email]

---

⭐ **Star this repository if you find it helpful!**
