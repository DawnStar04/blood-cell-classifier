"""Train a model and log the run to MLflow.

    python -m bloodcells.train --model small_cnn --lr 1e-3
    python -m bloodcells.train --model resnet18 --lr 1e-3 --backbone-lr-factor 0.1
"""
import argparse
import random
from pathlib import Path

import mlflow
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .data import load_split, make_loader
from .models import build_model, param_groups


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["small_cnn", "resnet18"], default="resnet18")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr-factor", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--image-size", type=int, choices=[28, 64, 128, 224], default=64)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--patience", type=int, default=5, help="stop after this many epochs without improvement")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--synthetic", action="store_true", help="fake data, to test the code only")
    p.add_argument("--out", default=None, help="checkpoint path (default artifacts/<model>.pt)")
    return p.parse_args(argv)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None, scaler=None):
    """One pass over the data. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:  # step was not skipped by AMP
                    scheduler.step()
            total += loss.item() * len(y)
            preds.append(logits.argmax(1).cpu())
            targets.append(y.cpu())
    preds, targets = torch.cat(preds), torch.cat(targets)
    return {
        "loss": total / len(targets),
        "accuracy": (preds == targets).float().mean().item(),
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
    }


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out or f"artifacts/{args.model}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)

    train = load_split("train", args.image_size, args.synthetic)
    val = load_split("val", args.image_size, args.synthetic)
    train_loader = make_loader(*train, args.batch_size, train=True, augment=not args.no_augment, workers=args.workers)
    val_loader = make_loader(*val, args.batch_size, workers=args.workers)
    print(f"device={device} train={len(train[1])} val={len(val[1])}")

    model = build_model(args.model, dropout=args.dropout, pretrained=not args.no_pretrained).to(device)
    groups = param_groups(model, args.model, args.lr, args.backbone_lr_factor)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    # Warm up, then decay: large early steps can wreck the pretrained weights.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups],
        total_steps=args.epochs * len(train_loader), pct_start=0.2,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("smoke-test" if args.synthetic else "blood-cells")
    best_f1, stale = -1.0, 0
    with mlflow.start_run(run_name=args.model):
        mlflow.log_params(vars(args))
        for epoch in range(1, args.epochs + 1):
            tr = run_epoch(model, train_loader, loss_fn, device, optimizer, scheduler, scaler)
            va = run_epoch(model, val_loader, loss_fn, device)
            mlflow.log_metrics({f"train_{k}": v for k, v in tr.items()}, step=epoch)
            mlflow.log_metrics({f"val_{k}": v for k, v in va.items()}, step=epoch)
            print(f"epoch {epoch:02d}  train loss {tr['loss']:.4f}  val loss {va['loss']:.4f}  val macro-F1 {va['macro_f1']:.4f}")
            # Choose the best epoch on validation. The test set stays untouched.
            if va["macro_f1"] > best_f1:
                best_f1, stale = va["macro_f1"], 0
                torch.save({"state_dict": model.state_dict(), "config": vars(args)}, out)
            else:
                stale += 1
                if stale >= args.patience:
                    print("early stopping")
                    break
        mlflow.log_metric("best_val_macro_f1", best_f1)
    print(f"best val macro-F1 {best_f1:.4f}, saved to {out}")
    return best_f1


if __name__ == "__main__":
    main()
