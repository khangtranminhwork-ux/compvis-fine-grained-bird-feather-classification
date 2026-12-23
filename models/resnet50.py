"""ResNet-50 (He et al., 2016): ImageNet backbone, global average pooling,
linear classifier. Standard CNN baseline to compare against B-CNN."""
import torch.nn as nn
from torchvision import models as tvm

from registry import register


class ResNet50(nn.Module):
    # 2048-d pooled features are not L2-normalised, so (unlike B-CNN) the head
    # does not need lr ~ 1. Fine-tune lr matches B-CNN.
    hparams = dict(lr=1e-2, finetune_lr=1e-3, weight_decay=1e-4)

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.resnet50(weights=weights)
        # everything up to and including global average pooling (drop the ImageNet fc)
        self.features = nn.Sequential(*list(net.children())[:-1])
        self.fc = nn.Linear(net.fc.in_features, num_classes)
        self.frozen = False

    def set_backbone_trainable(self, flag: bool):
        self.frozen = not flag
        for p in self.features.parameters():
            p.requires_grad = flag

    def train(self, mode: bool = True):
        # requires_grad=False does not stop BatchNorm from updating its running
        # statistics, so keep the frozen backbone in eval mode during warm-up.
        super().train(mode)
        if self.frozen:
            self.features.eval()
        return self

    def forward(self, x):                          # B,3,H,W
        f = self.features(x).flatten(1)            # B,2048
        return self.fc(f)                          # B,num_classes


@register("resnet50")
def build_resnet50(num_classes, pretrained=True, **_):
    return ResNet50(num_classes, pretrained)
