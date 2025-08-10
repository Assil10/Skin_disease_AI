import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_labels(labels: List[str], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(i): cls for i, cls in enumerate(labels)}, f, indent=2, ensure_ascii=False)


def load_labels(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        mapping: Dict[str, str] = json.load(f)
    indexed: List[Tuple[int, str]] = sorted(((int(k), v) for k, v in mapping.items()), key=lambda x: x[0])
    return [v for _, v in indexed]


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
