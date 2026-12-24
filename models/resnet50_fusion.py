"""ResNet-50 with Handcrafted Feature Fusion:
Concatenates ResNet-50 pooled features with normalized domain descriptors."""
import torch
import torch.nn as nn

from registry import register
from .resnet50 import ResNet50


class ResNet50Fusion(ResNet50):
    # hparams, set_backbone_trainable() and the frozen-BatchNorm train() override
    # are inherited from ResNet50, so both models train the same way.
    uses_handcrafted = True

    def __init__(self, num_classes, pretrained=True, handcrafted_dim=0):
        super().__init__(num_classes, pretrained)
        self.handcrafted_dim = int(handcrafted_dim)
        if self.handcrafted_dim > 0:
            self.fc = nn.Linear(self.fc.in_features + self.handcrafted_dim, num_classes)

    def extract_features(self, x):
        return self.features(x).flatten(1)         # B,2048

    def forward(self, x, handcrafted=None):
        f = self.extract_features(x)
        if self.handcrafted_dim > 0:
            if handcrafted is None:
                raise ValueError("This model was built to use handcrafted features")
            f = f.float()
            h = nn.functional.normalize(handcrafted.float(), dim=1)
            # The pooled features are not unit length, so scale the descriptor to
            # their norm. Both branches then carry equal weight (as in bcnn_fusion)
            # and the image part stays identical to resnet50.
            h = h * f.norm(dim=1, keepdim=True).detach()
            f = torch.cat([f, h], dim=1)
        return self.fc(f)                          # B,num_classes


@register("resnet50_fusion")
def build_resnet50_fusion(num_classes, pretrained=True, handcrafted_dim=0, **_):
    return ResNet50Fusion(num_classes, pretrained=pretrained, handcrafted_dim=handcrafted_dim)
