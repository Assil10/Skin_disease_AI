import argparse
import io
import json
import os
from typing import Dict, List

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
import yaml

from .utils import load_labels
from .products import load_products_csv, get_products_for_condition


def build_transforms(size: int = 224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_model(checkpoint_path: str, num_classes: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_name = ckpt.get("config", {}).get("model", "efficientnet_b0")
    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, num_classes)
    elif model_name == "resnet18":
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, num_classes)
    elif model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = torch.nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model in checkpoint: {model_name}")

    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model, device


def predict_image(model, device, image: Image.Image, labels: List[str], topk: int = 3):
    tf = build_transforms()
    x = tf(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    top_idx = probs.argsort()[::-1][:topk]
    results = [
        {"label": labels[i], "confidence": float(probs[i])}
        for i in top_idx
    ]
    return results


def load_recommendations(path: str) -> Dict[str, Dict[str, str]]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def attach_enrichment(result: Dict, static_recs: Dict[str, Dict[str, str]], products_by_type: Dict[str, List[Dict[str, str]]]):
    label = result["label"]
    payload = {}
    if label in static_recs:
        payload["guidance"] = static_recs[label]
    products = get_products_for_condition(products_by_type, label, max_items=3)
    if products:
        payload["products"] = products
    if payload:
        result["recommendation"] = payload
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--image_path", required=True)
    ap.add_argument("--recommendations", default=os.path.join("src", "recommendations.yaml"))
    ap.add_argument("--products_csv", default="")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    labels = load_labels(args.labels)
    model, device = load_model(args.checkpoint, num_classes=len(labels))

    image = Image.open(args.image_path).convert("RGB")
    results = predict_image(model, device, image, labels, topk=args.topk)

    static_recs = load_recommendations(args.recommendations)
    products_by_type = load_products_csv(args.products_csv) if args.products_csv else {}
    results = [attach_enrichment(r, static_recs, products_by_type) for r in results]

    print(json.dumps({"predictions": results}, indent=2))


if __name__ == "__main__":
    main()
