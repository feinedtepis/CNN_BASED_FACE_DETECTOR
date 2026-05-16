import torch
from torch import nn
from torchvision import models


class CustomCNN(nn.Module):
    def __init__(self, stride: int = 1, padding: int = 1, dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=stride, padding=padding),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, stride=1, padding=padding),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, stride=1, padding=padding),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_resnet18(num_classes: int = 2, freeze_backbone: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(in_features, num_classes),
    )
    return model


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class XceptionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, reps: int, stride: int = 1, grow_first: bool = True):
        super().__init__()
        layers = []
        channels = in_channels

        for rep in range(reps):
            layers.append(nn.ReLU(inplace=True))
            next_channels = out_channels if (grow_first and rep == 0) else channels
            layers.append(SeparableConv2d(channels, next_channels))
            layers.append(nn.BatchNorm2d(next_channels))
            channels = next_channels

        if not grow_first and channels != out_channels:
            layers.append(nn.ReLU(inplace=True))
            layers.append(SeparableConv2d(channels, out_channels))
            layers.append(nn.BatchNorm2d(out_channels))
            channels = out_channels

        if stride != 1:
            layers.append(nn.MaxPool2d(3, stride=stride, padding=1))

        self.layers = nn.Sequential(*layers)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x) + self.shortcut(x)


class XceptionCNN(nn.Module):
    """Xception CNN layout matching RamadhanZome/deepfake-xception."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = XceptionBlock(64, 128, reps=2, stride=2, grow_first=True)
        self.block2 = XceptionBlock(128, 256, reps=2, stride=2, grow_first=True)
        self.block3 = XceptionBlock(256, 728, reps=2, stride=2, grow_first=True)
        self.middle_flow = nn.Sequential(
            *[XceptionBlock(728, 728, reps=3, stride=1, grow_first=True) for _ in range(8)]
        )
        self.block4 = XceptionBlock(728, 1024, reps=2, stride=2, grow_first=True)

        self.sepconv1 = SeparableConv2d(1024, 1536)
        self.bn3 = nn.BatchNorm2d(1536)
        self.sepconv2 = SeparableConv2d(1536, 2048)
        self.bn4 = nn.BatchNorm2d(2048)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.middle_flow(x)
        x = self.block4(x)
        x = torch.relu(self.bn3(self.sepconv1(x)))
        x = torch.relu(self.bn4(self.sepconv2(x)))
        x = torch.mean(x, dim=(2, 3))
        return self.fc(x)
