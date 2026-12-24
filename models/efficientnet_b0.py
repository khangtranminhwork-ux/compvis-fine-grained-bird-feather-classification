"""EfficientNet-B0 (Tan & Le, 2019): ImageNet backbone, global average pooling,
dropout, linear classifier."""
import torch.nn as nn
from torchvision import models as tvm

from registry import register


class EfficientNetB0(nn.Module):
    # same as ResNet50, to keep the comparison simple
    hparams = dict(lr=1e-2, finetune_lr=1e-3, weight_decay=1e-4)

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.efficientnet_b0(weights=weights)
        self.features = nn.Sequential(net.features, net.avgpool)
        self.dropout = nn.Dropout(net.classifier[0].p)
        self.fc = nn.Linear(net.classifier[1].in_features, num_classes)
        self.frozen = False

    def set_backbone_trainable(self, flag: bool):
        self.frozen = not flag
        for p in self.features.parameters():
            p.requires_grad = flag

    def train(self, mode: bool = True):
        # keep BatchNorm statistics fixed while the backbone is frozen
        super().train(mode)
        if self.frozen:
            self.features.eval()
        return self

    def forward(self, x):                          # B,3,H,W
        f = self.features(x).flatten(1)            # B,1280
        return self.fc(self.dropout(f))            # B,num_classes


@register("efficientnet_b0")
def build_efficientnet_b0(num_classes, pretrained=True, **_):
    return EfficientNetB0(num_classes, pretrained)
