"""EfficientNet-B0 with Handcrafted Feature Fusion:
Concatenates EfficientNet-B0 pooled features with normalized domain descriptors."""
import torch
import torch.nn as nn

from registry import register
from .efficientnet_b0 import EfficientNetB0


class EfficientNetB0Fusion(EfficientNetB0):
    uses_handcrafted = True

    def __init__(self, num_classes, pretrained=True, handcrafted_dim=0):
        super().__init__(num_classes, pretrained)
        self.handcrafted_dim = int(handcrafted_dim)
        if self.handcrafted_dim > 0:
            self.fc = nn.Linear(self.fc.in_features + self.handcrafted_dim, num_classes)

    def extract_features(self, x):
        return self.features(x).flatten(1)         # B,1280

    def forward(self, x, handcrafted=None):
        f = self.extract_features(x).float()
        if self.handcrafted_dim == 0:
            return self.fc(self.dropout(f))
        if handcrafted is None:
            raise ValueError("This model was built to use handcrafted features")
        h = nn.functional.normalize(handcrafted.float(), dim=1)
        # scale the descriptor to the length of the image features (equal weight)
        h = h * f.norm(dim=1, keepdim=True).detach()
        # dropout on the image part only, as in the baseline
        return self.fc(torch.cat([self.dropout(f), h], dim=1))


@register("efficientnet_b0_fusion")
def build_efficientnet_b0_fusion(num_classes, pretrained=True, handcrafted_dim=0, **_):
    return EfficientNetB0Fusion(num_classes, pretrained=pretrained, handcrafted_dim=handcrafted_dim)
