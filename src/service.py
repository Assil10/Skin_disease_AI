from typing import List

import io
import json
import os

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image

from .inference import load_model, predict_image, load_recommendations
from .utils import load_labels
from .products import load_products_csv, get_products_for_condition

DEFAULT_CHECKPOINT = os.environ.get("SKINAI_CHECKPOINT", os.path.join("outputs", "best_model.pth"))
DEFAULT_LABELS = os.environ.get("SKINAI_LABELS", os.path.join("outputs", "labels.json"))
DEFAULT_RECS = os.environ.get("SKINAI_RECS", os.path.join("src", "recommendations.yaml"))
DEFAULT_PRODUCTS_CSV = os.environ.get("SKINAI_PRODUCTS_CSV", "")

app = FastAPI(title="Skin Condition Classifier (non-diagnostic)")


@app.get("/")
def root():
    return {
        "name": "Skin Condition Classifier",
        "disclaimer": "Non-diagnostic educational tool. For medical concerns, see a dermatologist.",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not os.path.isfile(DEFAULT_CHECKPOINT) or not os.path.isfile(DEFAULT_LABELS):
        raise HTTPException(status_code=500, detail="Model artifacts not found. Train the model first.")

    labels = load_labels(DEFAULT_LABELS)
    model, device = load_model(DEFAULT_CHECKPOINT, num_classes=len(labels))

    content = await file.read()
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    preds = predict_image(model, device, image, labels, topk=3)
    
    # Load recommendations and products
    static_recs = load_recommendations(DEFAULT_RECS)
    products_by_type = load_products_csv(DEFAULT_PRODUCTS_CSV) if DEFAULT_PRODUCTS_CSV else {}
    
    # Enrich predictions with recommendations
    enriched_preds = []
    for pred in preds:
        payload = {}
        if pred["label"] in static_recs:
            payload["guidance"] = static_recs[pred["label"]]
        products = get_products_for_condition(products_by_type, pred["label"], max_items=3)
        if products:
            payload["products"] = products
        if payload:
            pred["recommendation"] = payload
        enriched_preds.append(pred)

    return {
        "predictions": enriched_preds,
        "disclaimer": "This is not a medical diagnosis. Consult a dermatologist for concerns.",
    }
