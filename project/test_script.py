import sys
import argparse
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

PROJECT_PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_PKG_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from project.dataset import CLASSES, IDX_TO_CLASS
from project.model import get_model

CKPT_DIR = PROJECT_PKG_DIR / "checkpoints"
SUB_DIR = PROJECT_PKG_DIR / "submissions"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

MODEL_WEIGHTS = {
    "vgg": 0.15,
    "resnet": 0.18,
    "multiscale": 0.27,
    "attention": 0.32,
    "vit": 0.08,
}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Matches the validation/test transform used during training
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def resolve_image_path(test_dir, image_id):
    raw = str(image_id).strip()
    candidate = test_dir / raw
    if candidate.is_file():
        return candidate
    for ext in IMG_EXTS:
        for variant in (ext, ext.upper()):
            p = test_dir / f"{raw}{variant}"
            if p.is_file():
                return p
    raise FileNotFoundError(f"Image not found for image_id='{raw}' in {test_dir}")


def build_samples(test_dir, csv_path=None):
    samples = []

    if csv_path is not None:
        df = pd.read_csv(csv_path, dtype=str)
        if "image_id" not in df.columns:
            raise ValueError(f"CSV must have an 'image_id' column. Found: {df.columns.tolist()}")
        has_labels = "label" in df.columns

        for _, row in df.iterrows():
            img_id = row["image_id"].strip()
            path = resolve_image_path(test_dir, img_id)
            if has_labels:
                lbl_name = row["label"].strip()
                if lbl_name not in CLASS_TO_IDX:
                    raise ValueError(f"Unknown label '{lbl_name}' for image_id='{img_id}'")
                samples.append((path, img_id, CLASS_TO_IDX[lbl_name]))
            else:
                samples.append((path, img_id, -1))
        return samples, has_labels

    # No CSV provided: check for class subfolders first (ImageFolder layout)
    subdirs = sorted(d for d in test_dir.iterdir() if d.is_dir())
    class_dirs = [d for d in subdirs if d.name in CLASS_TO_IDX]

    if class_dirs:
        for cdir in class_dirs:
            files = sorted(
                p for p in cdir.iterdir()
                if p.is_file() and p.suffix.lower() in IMG_EXTS
            )
            for p in files:
                samples.append((p, f"{cdir.name}/{p.name}", CLASS_TO_IDX[cdir.name]))
        return samples, True

    # Flat folder of unlabeled images
    files = sorted(
        p for p in test_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not files:
        raise FileNotFoundError(
            f"No images found in {test_dir}. Point --test-dir directly to the image folder."
        )
    for p in files:
        samples.append((p, p.stem, -1))
    return samples, False


class UnseenDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, image_id, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), image_id, label


@torch.no_grad()
def predict_probs(model, loader, device, use_tta=True):
    model.eval()
    all_probs = []

    for x, _, _ in loader:
        x = x.to(device)
        p0 = torch.softmax(model(x), dim=1)
        if use_tta:
            p1 = torch.softmax(model(torch.flip(x, dims=[3])), dim=1)
            p2 = torch.softmax(model(torch.flip(x, dims=[2])), dim=1)
            p3 = torch.softmax(model(torch.rot90(x, k=1, dims=[2, 3])), dim=1)
            probs = (p0 + p1 + p2 + p3) / 4.0
        else:
            probs = p0
        all_probs.append(probs.cpu())

    return torch.cat(all_probs, dim=0)


def load_trained_model(name, device):
    ckpt_path = CKPT_DIR / f"{name}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = get_model(name).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model


def main():
    parser = argparse.ArgumentParser(description="Run the 5-model weighted Ensemble on an unseen test set.")
    parser.add_argument("--test-dir", required=True, help="Path to unseen test images folder")
    parser.add_argument("--csv", default=None, help="Optional CSV with 'image_id' (and optional 'label')")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", default="sub_ensemble_unseen.csv")
    parser.add_argument("--no-tta", action="store_true", help="Disable 4-way TTA (single view, 4x faster)")
    args = parser.parse_args()

    test_dir = Path(args.test_dir)
    csv_path = Path(args.csv) if args.csv else None
    use_tta = not args.no_tta
    mode = "with TTA" if use_tta else "no TTA"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples, has_labels = build_samples(test_dir, csv_path)

    dataset = UnseenDataset(samples, EVAL_TRANSFORM)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    w_sum = sum(MODEL_WEIGHTS.values())
    ens_probs = None

    for name, w in MODEL_WEIGHTS.items():
        model = load_trained_model(name, device)
        probs = predict_probs(model, loader, device, use_tta=use_tta)
        weighted = (w / w_sum) * probs
        ens_probs = weighted if ens_probs is None else ens_probs + weighted
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pred_idxs = ens_probs.argmax(1)
    pred_labels = [IDX_TO_CLASS[i] for i in pred_idxs.tolist()]

    if has_labels:
        true_labels = torch.tensor([s[2] for s in samples], dtype=torch.long)
        correct = (pred_idxs == true_labels).sum().item()
        acc = correct / len(true_labels)
        print(f"[Ensemble] Unseen Test Accuracy ({mode}): {acc:.4f} ({acc * 100:.2f}%, {correct}/{len(true_labels)})")

    out_path = Path(args.out) if Path(args.out).is_absolute() else SUB_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"image_id": [s[1] for s in samples], "label": pred_labels})
    sub.to_csv(out_path, index=False)

    if not has_labels:
        print(f"Saved {out_path} ({len(sub)} rows)")


if __name__ == "__main__":
    main()