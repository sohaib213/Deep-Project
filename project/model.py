import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


# 1. VGG-Style Deep Plain CNN
class PlainVGGNet(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32), ConvBlock(32, 32), nn.MaxPool2d(2),
            ConvBlock(32, 64), ConvBlock(64, 64), nn.MaxPool2d(2),
            ConvBlock(64, 128), ConvBlock(128, 128), nn.MaxPool2d(2),
            ConvBlock(128, 256), ConvBlock(256, 256), nn.MaxPool2d(2),
            ConvBlock(256, 512), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


# 2. Custom Residual Network (Skip Connections)
class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class CustomResNet(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBlock(3, 32, k=3, s=2, p=1),
            nn.MaxPool2d(2),
        )
        self.stage1 = nn.Sequential(ResBlock(32, 64, stride=1), ResBlock(64, 64))
        self.stage2 = nn.Sequential(ResBlock(64, 128, stride=2), ResBlock(128, 128))
        self.stage3 = nn.Sequential(ResBlock(128, 256, stride=2), ResBlock(256, 256))
        self.stage4 = nn.Sequential(ResBlock(256, 512, stride=2), ResBlock(512, 512))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


# 3. Multi-Scale Inception-Style CNN (Parallel 1x1, 3x3, 5x5 Kernels)
class MultiScaleBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        b = out_c // 4
        self.b1 = ConvBlock(in_c, b, k=1, p=0)
        self.b3 = nn.Sequential(ConvBlock(in_c, b, k=1, p=0), ConvBlock(b, b, k=3, p=1))
        self.b5 = nn.Sequential(ConvBlock(in_c, b, k=1, p=0), ConvBlock(b, b, k=3, p=1), ConvBlock(b, b, k=3, p=1))
        self.bp = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), ConvBlock(in_c, out_c - 3 * b, k=1, p=0))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b3(x), self.b5(x), self.bp(x)], dim=1)


class MultiScaleNet(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(3, 32, s=2),
            nn.MaxPool2d(2),
            MultiScaleBlock(32, 64),
            nn.MaxPool2d(2),
            MultiScaleBlock(64, 128),
            nn.MaxPool2d(2),
            MultiScaleBlock(128, 256),
            nn.MaxPool2d(2),
            MultiScaleBlock(256, 384),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(384, num_classes),
        )

    def forward(self, x):
        return self.head(self.net(x))


# 4. Channel-Attention (Squeeze-and-Excitation) CNN
class SEBlock(nn.Module):
    def __init__(self, channels, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // r),
            nn.ReLU(inplace=True),
            nn.Linear(channels // r, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class AttentionBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(ConvBlock(in_c, out_c), ConvBlock(out_c, out_c))
        self.se = SEBlock(out_c)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.se(self.conv(x)))


class AttentionCNN(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.features = nn.Sequential(
            AttentionBlock(3, 32),
            AttentionBlock(32, 64),
            AttentionBlock(64, 128),
            AttentionBlock(128, 256),
            ConvBlock(256, 384),
            SEBlock(384),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(384, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))

def get_model(name, num_classes=11):
    if name == "vit":
        from .vit_model import VisionTransformer
        return VisionTransformer(num_classes=num_classes)

    registry = {
        "vgg": PlainVGGNet,
        "resnet": CustomResNet,
        "multiscale": MultiScaleNet,
        "attention": AttentionCNN,
    }

    return registry[name](num_classes=num_classes)
if __name__ == "__main__":
    x = torch.randn(2, 3, 256, 256)
    for name in ["vgg", "resnet", "multiscale", "attention"]:
        m = get_model(name)
        params = sum(p.numel() for p in m.parameters())
        print(f"{name:10s} | out: {tuple(m(x).shape)} | params: {params:,}")