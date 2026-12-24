"""Preprocessing shared by training, evaluation and the API (no PyTorch here).

Using one function everywhere avoids "training/serving skew": a model that scores
well offline but fails in production because its inputs are prepared differently.
"""
import numpy as np

CLASS_NAMES = [
    "basophil", "eosinophil", "erythroblast", "immature granulocyte",
    "lymphocyte", "monocyte", "neutrophil", "platelet",
]

# ImageNet statistics, because the pretrained ResNet was trained with them.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(images: np.ndarray) -> np.ndarray:
    """uint8 images (N, H, W, 3) -> normalised float32 (N, 3, H, W)."""
    x = (images.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(0, 3, 1, 2)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
