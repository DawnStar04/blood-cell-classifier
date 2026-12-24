"""The baseline CNN and the pretrained ResNet-18."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SmallCNN(nn.Module):
    """Baseline trained from scratch: 4 blocks of conv -> batch norm -> ReLU -> pool."""

    def __init__(self, num_classes=8, dropout=0.3):
        super().__init__()
        channels = [3, 32, 64, 128, 256]
        self.features = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2),
            ) for c_in, c_out in zip(channels, channels[1:])
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(channels[-1], num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name: str, num_classes=8, dropout=0.3, pretrained=True) -> nn.Module:
    if name == "small_cnn":
        return SmallCNN(num_classes, dropout)
    if name == "resnet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        # Replace the 1000-class ImageNet head with one for our classes.
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        return model
    raise ValueError(f"Unknown model: {name}")


def param_groups(model, name: str, lr: float, backbone_lr_factor: float):
    """Pretrained layers get a smaller learning rate than the new, random head."""
    if name != "resnet18":
        return [{"params": model.parameters(), "lr": lr}]
    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": backbone, "lr": lr * backbone_lr_factor}, {"params": head, "lr": lr}]


def last_conv_layer(model, name: str) -> nn.Module:
    return model.layer4[-1] if name == "resnet18" else model.features[-1][2]


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["config"]["model"], dropout=ckpt["config"]["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["config"]
