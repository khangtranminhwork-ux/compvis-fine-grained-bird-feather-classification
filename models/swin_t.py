"""Swin Transformer Tiny (Liu et al., 2021): ImageNet backbone, global average
pooling, linear classifier."""
import torch.nn as nn
from torchvision import models as tvm

from registry import register


class SwinT(nn.Module):
    # same as ResNet50, to keep the comparison simple
    hparams = dict(lr=1e-2, finetune_lr=1e-3, weight_decay=1e-4)

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = tvm.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.swin_t(weights=weights)
        self.features = nn.Sequential(net.features, net.norm, net.permute, net.avgpool)
        self.fc = nn.Linear(net.head.in_features, num_classes)
        self.frozen = False

    def set_backbone_trainable(self, flag: bool):
        self.frozen = not flag
        for p in self.features.parameters():
            p.requires_grad = flag

    def train(self, mode: bool = True):
        # turn off stochastic depth while the backbone is frozen
        super().train(mode)
        if self.frozen:
            self.features.eval()
        return self

    def forward(self, x):                          # B,3,H,W
        f = self.features(x).flatten(1)            # B,768
        return self.fc(f)                          # B,num_classes


@register("swin_t")
def build_swin_t(num_classes, pretrained=True, **_):
    return SwinT(num_classes, pretrained)
