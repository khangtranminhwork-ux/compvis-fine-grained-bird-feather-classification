"""Bilinear CNN (Lin et al., 2015), symmetric version: one VGG16 backbone,
outer product of its conv features with themselves, signed sqrt + L2 norm, linear."""
import torch
import torch.nn as nn
from torchvision import models as tvm

from registry import register


class BCNN(nn.Module):
    # The bilinear vector is L2-normalised (262144-d), so every entry is ~0.002 and
    # the linear layer needs a very large learning rate to learn (the original
    # B-CNN paper/code uses lr ~ 1 for this stage). Fine-tuning uses a small lr.
    hparams = dict(lr=1.0, finetune_lr=1e-3, weight_decay=1e-5)

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = tvm.vgg16(weights=weights)
        # conv1_1 ... relu5_3 (drop the final max-pool)
        self.features = nn.Sequential(*list(vgg.features.children())[:-1])
        self.fc = nn.Linear(512 * 512, num_classes)
        nn.init.kaiming_normal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def set_backbone_trainable(self, flag: bool):
        for p in self.features.parameters():
            p.requires_grad = flag

    def forward(self, x):
        f = self.features(x)                       # B,512,H,W
        B, C, H, W = f.shape
        f = f.reshape(B, C, H * W).float()
        with torch.autocast(device_type=f.device.type, enabled=False):
            b = torch.bmm(f, f.transpose(1, 2)) / (H * W)   # B,512,512
            b = b.reshape(B, C * C)
            b = torch.sign(b) * torch.sqrt(b.abs() + 1e-5)
            b = nn.functional.normalize(b, dim=1)
            return self.fc(b)


@register("bcnn")
def build_bcnn(num_classes, pretrained=True, **_):
    return BCNN(num_classes, pretrained)