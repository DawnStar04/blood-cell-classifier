"""Score a checkpoint on the test set. Run this once, after choosing your final model.

    python -m bloodcells.evaluate --checkpoint artifacts/resnet18.pt
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from .data import load_split, make_loader
from .models import last_conv_layer, load_checkpoint
from .preprocessing import CLASS_NAMES, preprocess


@torch.no_grad()
def predict(model, images, labels, device):
    loader = make_loader(images, labels, workers=0)
    return torch.cat([model(x.to(device)).argmax(1).cpu() for x, _ in loader]).numpy()


def grad_cam(model, layer, x):
    """Where did the model look? Weight each feature map by its average gradient."""
    store = {}

    def hook(_module, _inputs, output):
        store["maps"] = output
        output.register_hook(lambda grad: store.update(grads=grad))

    handle = layer.register_forward_hook(hook)
    logits = model(x)
    handle.remove()
    logits.max(1).values.sum().backward()
    weights = store["grads"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["maps"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp(min=1e-8)
    return cam[:, 0].detach().cpu().numpy()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/resnet18.pt")
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_checkpoint(args.checkpoint, device)
    images, labels = load_split("test", config["image_size"], config["synthetic"])
    preds = predict(model, images, labels, device)

    ids = list(range(len(CLASS_NAMES)))
    kw = dict(labels=ids, target_names=CLASS_NAMES, zero_division=0)
    print(classification_report(labels, preds, digits=4, **kw))
    report = classification_report(labels, preds, output_dict=True, **kw)
    report["synthetic_data"] = config["synthetic"]
    base = Path(args.checkpoint).with_suffix("")
    Path(f"{base}_test_report.json").write_text(json.dumps(report, indent=2))

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        labels, preds, labels=ids, display_labels=CLASS_NAMES, ax=ax,
        xticks_rotation=45, cmap="Blues", colorbar=False)
    fig.tight_layout(); fig.savefig(f"{base}_confusion_matrix.png", dpi=150); plt.close(fig)

    # Show mistakes first: they teach you the most about the model.
    order = np.argsort(preds == labels, kind="stable")[:8]
    x = torch.from_numpy(preprocess(images[order])).to(device)
    cams = grad_cam(model, last_conv_layer(model, config["model"]), x)
    fig, axes = plt.subplots(2, len(order), figsize=(2.2 * len(order), 5))
    for col, (i, cam) in enumerate(zip(order, cams)):
        axes[0, col].imshow(images[i])
        axes[0, col].set_title(f"true: {CLASS_NAMES[labels[i]]}\npred: {CLASS_NAMES[preds[i]]}", fontsize=7)
        axes[1, col].imshow(images[i]); axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
        axes[0, col].axis("off"); axes[1, col].axis("off")
    fig.tight_layout(); fig.savefig(f"{base}_gradcam.png", dpi=150); plt.close(fig)
    print(f"saved report, confusion matrix and Grad-CAM next to {args.checkpoint}")


if __name__ == "__main__":
    main()
