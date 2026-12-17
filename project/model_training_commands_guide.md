# Model Training Commands Guide (30 Epochs)

Run all commands below from the project root directory: `D:\projects\Deep-Project`.

---

## 1. Run Individual Models (30 Epochs)

### VGG
```powershell
& 'C:\Users\Support\AppData\Local\Programs\Python\Python314\python.exe' project/train.py --model vgg --epochs 30
```

### ResNet
```powershell
& 'C:\Users\Support\AppData\Local\Programs\Python\Python314\python.exe' project/train.py --model resnet --epochs 30
```

### Multi-Scale
```powershell
& 'C:\Users\Support\AppData\Local\Programs\Python\Python314\python.exe' project/train.py --model multiscale --epochs 30
```

### Attention
```powershell
& 'C:\Users\Support\AppData\Local\Programs\Python\Python314\python.exe' project/train.py --model attention --epochs 30
```

### Vision Transformer (ViT)
```powershell
& 'C:\Users\Support\AppData\Local\Programs\Python\Python314\python.exe' project/train.py --model vit --epochs 30
```

---

## 2. Run All Models + Generate Ensemble (30 Epochs)

The `--model all` option excludes ViT. Train it separately with `--model vit`.

Trains `vgg`, `resnet`, `multiscale`, and `attention` sequentially and combines their test predictions into `submissions/sub_ensemble.csv`:

```powershell
& 'C:\Users\Support\AppData\Local\Programs\Python\Python314\python.exe' project/train.py --model all --epochs 30
```

---

## 3. Team Member Quick Note (Standard Python Path)

If a team member has `python` configured globally or is inside an activated virtual environment (`.venv`), they can use the shorter command:

```powershell
python project/train.py --model vgg --epochs 30
python project/train.py --model resnet --epochs 30
python project/train.py --model multiscale --epochs 30
python project/train.py --model attention --epochs 30
python project/train.py --model vit --epochs 30
python project/train.py --model all --epochs 30
```

---

## 4. Optional Hyperparameter Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--model` | `vgg` | Model architecture (`vgg`, `resnet`, `multiscale`, `attention`, `vit`, `all`) |
| `--epochs` | `30` | Number of training epochs |
| `--batch-size` | `32` | Training and evaluation batch size |
| `--lr` | `1e-3` (CNNs), `3e-4` (ViT) | Initial learning rate for AdamW. ViT reaches its peak rate after 3 warmup epochs. |

**Example with custom batch size and learning rate:**
```powershell
python project/train.py --model resnet --epochs 30 --batch-size 64 --lr 5e-4
```