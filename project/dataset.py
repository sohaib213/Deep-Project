import os
import random
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from pathlib import Path

CLASSES = [
    "baseball_field", "beach", "dense_residential", "medium_residential",
    "sparse_residential", "forest", "parking_lot", "river",
    "storage_tanks", "harbor", "farmland"
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}


class Random90Rotate:
    def __call__(self, img):
        return TF.rotate(img, random.choice([0, 90, 180, 270]))


class AerialDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, is_test=False):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = str(self.df.loc[idx, "image_id"])
        path = os.path.join(self.img_dir, f"{img_id}.jpg")
        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        if self.is_test:
            return img, img_id

        label = CLASS_TO_IDX[self.df.loc[idx, "label"]]
        return img, torch.tensor(label, dtype=torch.long)



BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "Data"


def build_loaders(batch_size=32, img_size=224, val_split=0.2, seed=42):
    df = pd.read_csv(DATA_ROOT / "labels.csv")
    test_df = pd.read_csv(DATA_ROOT / "test.csv")

    train_df, val_df = train_test_split(
        df, test_size=val_split, stratify=df["label"], random_state=seed
    )

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        Random90Rotate(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.04),
        transforms.ToTensor(),
        norm,
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])

    train_ds = AerialDataset(train_df, DATA_ROOT / "data", train_tf)
    val_ds = AerialDataset(val_df, DATA_ROOT / "data", eval_tf)
    test_ds = AerialDataset(test_df, DATA_ROOT / "test", eval_tf, is_test=True)

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_pin_memory)

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, _, _ = build_loaders()
    x, y = next(iter(train_loader))
    print(x.shape, y.shape)