from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


class ResNet34Segmentation(nn.Module):
    def __init__(self, input_channels: int = 5, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        self.encoder = models.resnet34(weights=weights)

        old_conv = self.encoder.conv1
        new_conv = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            if weights is not None:
                rgb_channels = min(3, input_channels)
                new_conv.weight[:, :rgb_channels] = old_conv.weight[:, :rgb_channels]
                if input_channels > 3:
                    avg_weight = old_conv.weight.mean(dim=1, keepdim=True)
                    for index in range(3, input_channels):
                        new_conv.weight[:, index : index + 1] = avg_weight * 0.1
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        self.encoder.conv1 = new_conv

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(64, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.final = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
        )
        self.dropout = nn.Dropout2d(0.1)

    def _center_crop(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _, _, target_h, target_w = target.shape
        _, _, x_h, x_w = x.shape
        start_h = (x_h - target_h) // 2
        start_w = (x_w - target_w) // 2
        return x[:, :, start_h : start_h + target_h, start_w : start_w + target_w]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder.conv1(x)
        x = self.encoder.bn1(x)
        x = self.encoder.relu(x)
        x = self.encoder.maxpool(x)

        x1 = self.encoder.layer1(x)
        x2 = self.encoder.layer2(x1)
        x3 = self.encoder.layer3(x2)
        x4 = self.encoder.layer4(x3)

        x = self.up1(x4)
        x = self._center_crop(x, x3) + x3
        x = self.dropout(x)

        x = self.up2(x)
        x = self._center_crop(x, x2) + x2
        x = self.dropout(x)

        x = self.up3(x)
        x = self._center_crop(x, x1) + x1

        x = self.up4(x)
        return self.final(x)


def get_model(name: str, input_channels: int, pretrained: bool = True) -> nn.Module:
    normalized = name.lower()
    if normalized != "resnet34":
        raise ValueError(
            f"Unsupported model '{name}'. The cleaned baseline currently keeps only 'resnet34'."
        )
    return ResNet34Segmentation(input_channels=input_channels, pretrained=pretrained)
