import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

PROJECT_PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_PKG_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from project.dataset import build_loaders, IDX_TO_CLASS
from project.model import get_model

# Output folders within the project
CKPT_DIR = PROJECT_PKG_DIR / "checkpoints"
SUB_DIR = PROJECT_PKG_DIR / "submissions"


def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    use_amp = device.type == "cuda"

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        with torch.amp.autocast(device.type, enabled=use_amp):
            out = model(x)
            loss = criterion(out, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    all_probs, all_ids = [], []

    for x, img_ids in loader:
        x = x.to(device)
        # 4-way Test-Time Augmentation (original + horizontal flip + vertical flip + 90-deg rot)
        p0 = torch.softmax(model(x), dim=1)
        p1 = torch.softmax(model(torch.flip(x, dims=[3])), dim=1)
        p2 = torch.softmax(model(torch.flip(x, dims=[2])), dim=1)
        p3 = torch.softmax(model(torch.rot90(x, k=1, dims=[2, 3])), dim=1)

        probs = (p0 + p1 + p2 + p3) / 4.0
        all_probs.append(probs.cpu())
        all_ids.extend(img_ids)

    return torch.cat(all_probs, dim=0), all_ids


def save_submission(probs, img_ids, out_path):
    preds = [IDX_TO_CLASS[i] for i in probs.argmax(1).tolist()]
    sub = pd.DataFrame({"image_id": img_ids, "label": preds})
    sub.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(sub)} rows)")


def run_training(model_name, epochs=30, batch_size=32, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training [{model_name}] on {device} for {epochs} epochs")

    CKPT_DIR.mkdir(exist_ok=True)
    SUB_DIR.mkdir(exist_ok=True)

    train_loader, val_loader, test_loader = build_loaders(batch_size=batch_size)
    model = get_model(model_name).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    best_acc = 0.0
    ckpt_path = CKPT_DIR / f"{model_name}_best.pt"

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), ckpt_path)
            mark = "  <-- best"

        print(f"Epoch {epoch:02d}/{epochs} | Train: {tr_loss:.4f} ({tr_acc:.4f}) | Val: {va_loss:.4f} ({va_acc:.4f}){mark}")

    print(f"\nBest Val Accuracy [{model_name}]: {best_acc:.4f}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    probs, img_ids = predict_probs(model, test_loader, device)
    save_submission(probs, img_ids, SUB_DIR / f"sub_{model_name}.csv")
    return probs, img_ids


def train_vit_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite ViT training loss")

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


def vit_scheduler(optimizer, epochs):
    def factor(i):
        if i < 3:
            return (i + 1) / 3
        progress = (i - 3) / max(1, epochs - 3)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_vit_training(epochs=30, batch_size=32, lr=3e-4):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = build_loaders(batch_size=batch_size)
    model = get_model("vit").float().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = vit_scheduler(optimizer, epochs)

    CKPT_DIR.mkdir(exist_ok=True)
    results = PROJECT_PKG_DIR / "results"
    results.mkdir(exist_ok=True)
    name = "vit_local" if (CKPT_DIR / "vit_best.pt").exists() else "vit"
    ckpt_path = CKPT_DIR / f"{name}_best.pt"
    best_acc, history = -1.0, []
    print(f"Training [vit] on {device} for {epochs} epochs (FP32). Saving to {ckpt_path}")

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        rate = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_vit_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        if not math.isfinite(va_loss):
            raise FloatingPointError("Non-finite ViT validation loss")
        scheduler.step()

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), ckpt_path)

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_accuracy=tr_acc,
                            val_loss=va_loss, val_accuracy=va_acc, learning_rate=rate,
                            epoch_time_sec=round(time.perf_counter() - start, 2)))
        pd.DataFrame(history).to_csv(results / f"{name}_history.csv", index=False)
        print(f"Epoch {epoch:02d}/{epochs} | Train: {tr_loss:.4f} ({tr_acc:.2%}) | "
              f"Val: {va_loss:.4f} ({va_acc:.2%}) | LR: {rate:.8f}", flush=True)

    print(f"Best ViT validation accuracy: {best_acc:.4%} | {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="vgg",
                        choices=["vgg", "resnet", "multiscale", "attention", "vit", "all"],
                        help="Choose vit separately. The all option trains the four CNNs.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, help="Defaults to 0.0003 for ViT and 0.001 for CNNs")
    args = parser.parse_args()
    if args.model == "vit" and (args.epochs < 1 or args.batch_size < 1):
        parser.error("ViT epochs and batch size must be positive.")
    if args.lr is None:
        args.lr = 3e-4 if args.model == "vit" else 1e-3

    if args.model == "all":
        all_probs = []
        img_ids = None
        for name in ["vgg", "resnet", "multiscale", "attention"]:
            probs, img_ids = run_training(name, args.epochs, args.batch_size, args.lr)
            all_probs.append(probs)
        ensemble_probs = sum(all_probs) / len(all_probs)
        save_submission(ensemble_probs, img_ids, SUB_DIR / "sub_ensemble.csv")
    elif args.model == "vit":
        run_vit_training(args.epochs, args.batch_size, args.lr)
    else:
        run_training(args.model, args.epochs, args.batch_size, args.lr)
