import sys
import argparse
from pathlib import Path
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_PKG_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from project.dataset import build_loaders, CLASSES, IDX_TO_CLASS
from project.model import get_model

CKPT_DIR = PROJECT_PKG_DIR / "checkpoints"
SUB_DIR = PROJECT_PKG_DIR / "submissions"
ALL_MODELS = ["vgg", "resnet", "multiscale", "attention"]


@torch.no_grad()
def predict_probs(model, loader, device, has_labels=False,use_tta=True):
    model.eval()
    all_probs, targets = [], []

    for x, target in loader:
        x = x.to(device)
        p0 = torch.softmax(model(x), dim=1)
        if use_tta:
            p1 = torch.softmax(model(torch.flip(x, dims=[3])), dim=1)
            p2 = torch.softmax(model(torch.flip(x, dims=[2])), dim=1)
            p3 = torch.softmax(model(torch.rot90(x, k=1, dims=[2, 3])), dim=1)
            probs = (p0 + p1 + p2 + p3) / 4.0
        else :
            probs = p0

        all_probs.append(probs.cpu())

        if has_labels:
            targets.append(target)
        else:
            targets.extend(target)

    all_probs = torch.cat(all_probs, dim=0)
    if has_labels:
        targets = torch.cat(targets, dim=0)
    return all_probs, targets


def load_trained_model(name, device):
    ckpt_path = CKPT_DIR / f"{name}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = get_model(name).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=ALL_MODELS + ["vit"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", default="sub_ensemble.csv")
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()

    use_tta = not args.no_tta
    mode = "with TTA" if use_tta else "no TTA"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SUB_DIR.mkdir(exist_ok=True)

    _, val_loader, test_loader = build_loaders(batch_size=args.batch_size)

    val_probs_list = []
    test_probs_list = []
    val_labels = None
    test_ids = None

    for name in args.models:
        model = load_trained_model(name, device)

        val_probs, val_labels = predict_probs(model, val_loader, device, has_labels=True, use_tta=use_tta)
        val_acc = (val_probs.argmax(1) == val_labels).float().mean().item()
        print(f"[{name:10s}] Val Accuracy ({mode}): {val_acc:.4f}")
        val_probs_list.append(val_probs)

        test_probs, test_ids = predict_probs(model, test_loader, device, has_labels=False, use_tta=use_tta)
        test_probs_list.append(test_probs)

    MODEL_WEIGHTS = {
        "vgg": 0.15,
        "resnet": 0.18,
        "multiscale": 0.27,
        "attention": 0.32,
        "vit": 0.08,
    }
    weights = [MODEL_WEIGHTS[name] for name in args.models]
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights]

    # Weighted soft-voting ensemble
    ens_val_probs = sum(w * p for w, p in zip(weights, val_probs_list))
    ens_preds = ens_val_probs.argmax(1)
    ens_acc = (ens_preds == val_labels).float().mean().item()
    print(f"\n[Ensemble  ] Val Accuracy ({len(args.models)} models, {mode}): {ens_acc:.4f}\n")

    print("Classification Report:")
    print(classification_report(val_labels.numpy(), ens_preds.numpy(), target_names=CLASSES, digits=4))

    print("Confusion Matrix:")
    cm_df = pd.DataFrame(
        confusion_matrix(val_labels.numpy(), ens_preds.numpy()),
        index=CLASSES,
        columns=CLASSES,
    )
    print(cm_df)

    # Save test submission
    ens_test_probs = sum(w * p for w, p in zip(weights, test_probs_list))
    final_labels = [IDX_TO_CLASS[i] for i in ens_test_probs.argmax(1).tolist()]
    sub = pd.DataFrame({"image_id": test_ids, "label": final_labels})
    out_path = SUB_DIR / args.out
    sub.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(sub)} rows)")


if __name__ == "__main__":
    main()