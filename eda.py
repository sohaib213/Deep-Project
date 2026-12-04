import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter


dataFolder = "Data"
DATA_DIR = f"{dataFolder}/data"
TEST_DIR = f"{dataFolder}/test"
LABELS_CSV = f"{dataFolder}/labels.csv"
TEST_CSV = f"{dataFolder}/test.csv"

# 1. Load CSVs
df = pd.read_csv(LABELS_CSV)
test_df = pd.read_csv(TEST_CSV)

print(f"Total training samples: {len(df)}")
print(f"Total test samples:     {len(test_df)}")
print(f"Missing values in labels.csv:\n{df.isnull().sum()}\n")

# 2. Check Class Distribution
class_counts = df["label"].value_counts()
print("Class Distribution:")
print(class_counts)
print(f"\nNumber of unique classes: {df['label'].nunique()}")

# Plot class distribution
plt.figure(figsize=(10, 5))
class_counts.plot(kind="bar", color="steelblue", edgecolor="black")
plt.title("Training Set Class Distribution")
plt.xlabel("Class")
plt.ylabel("Image Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.show()

# 3. Inspect Image Dimensions, Modes, and Corrupted Files
sizes = Counter()
modes = Counter()
corrupted = []

for img_id in df["image_id"]:
    img_path = os.path.join(DATA_DIR, f"{img_id}.jpg")
    try:
        with Image.open(img_path) as img:
            sizes[img.size] += 1   # (width, height)
            modes[img.mode] += 1   # e.g., 'RGB', 'L'
    except Exception as e:
        corrupted.append((img_id, str(e)))

print("\nImage Dimensions (Width, Height) in Train:")
for size, count in sizes.most_common():
    print(f"  {size}: {count} images")

print("\nColor Modes in Train:")
for mode, count in modes.items():
    print(f"  {mode}: {count} images")

if corrupted:
    print(f"\nWARNING: {len(corrupted)} corrupted images found:", corrupted[:5])
else:
    print("\nAll training images opened cleanly!")