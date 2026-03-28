"""
model.py
────────
Two CNN architectures for Range-Doppler-Angle map classification:

  RDMapCNN      — lightweight custom CNN (~200k params, fast to train)
  RDMapResNet   — ResNet-18 backbone adapted for 16-channel RDA maps
                  (better accuracy when you have more data)

Both accept input tensors of shape (B, 16, Nc, Ns//2) = (B, 16, 64, 512).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from config import RD_ROWS, RD_COLS, NUM_CLASSES

# ─────────────────────────────────────────────────────────────────────────────
# Model 1 — Lightweight Custom CNN
# ─────────────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv → BN → ReLU → optional MaxPool."""
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class RDMapCNN(nn.Module):
    """
    Custom lightweight CNN for (16, 64, 512) RD maps.
    """
    def __init__(self, in_channels=16, num_classes=NUM_CLASSES, dropout=0.5):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(1, 32, pool=True),
            ConvBlock(32, 64, pool=True),
            ConvBlock(64, 128, pool=True),
            ConvBlock(128, 256, pool=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # SQUISH the 16 channels down to 1 channel by taking the brightest (max) signal
        x = torch.max(x, dim=1, keepdim=True)[0] 
        
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# Model 2 — ResNet-18 Transfer Learning
# ─────────────────────────────────────────────────────────────────────────────

class RDMapResNet(nn.Module):
    """
    ResNet-18 adapted for 16-channel RD maps.
    """
    def __init__(self, in_channels=16, num_classes=NUM_CLASSES, pretrained=False, dropout=0.5):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)

        old_conv = backbone.conv1
        backbone.conv1 = nn.Conv2d(
            in_channels, old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )
        
        if pretrained:
            with torch.no_grad():
                mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
                backbone.conv1.weight = nn.Parameter(mean_weight.repeat(1, in_channels, 1, 1))

        in_feats = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_feats, num_classes)
        )
        self.backbone = backbone

    def freeze_backbone(self):
        for name, param in self.backbone.named_parameters():
            if "fc" not in name:
                param.requires_grad = False

    def unfreeze_all(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x)


def get_model(name="cnn", **kwargs):
    if name == "cnn":
        return RDMapCNN(**kwargs)
    elif name == "resnet":
        return RDMapResNet(**kwargs)
    else:
        raise ValueError(f"Unknown model: {name}. Choose 'cnn' or 'resnet'.")


if __name__ == "__main__":
    x = torch.randn(4, 16, RD_ROWS, RD_COLS)   # batch of 4
    for name in ["cnn", "resnet"]:
        model = get_model(name)
        out   = model(x)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[{name:6s}] output: {out.shape}  |  params: {n_params:,}")