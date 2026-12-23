"""Bilinear CNN with Handcrafted Feature Fusion:
Concatenates VGG16 bilinear features with normalized domain descriptors."""
import torch
import torch.nn as nn
from torchvision import models as tvm

from registry import register


class BCNNFusion(nn.Module):
    uses_handcrafted = True
    hparams = dict(lr=1.0, finetune_lr=1e-3, weight_decay=1e-5)

    def __init__(self, num_classes, pretrained=True, handcrafted_dim=0):
        super().__init__()
        self.handcrafted_dim = int(handcrafted_dim)

        weights = tvm.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = tvm.vgg16(weights=weights)
        self.features = nn.Sequential(*list(vgg.features.children())[:-1])

        in_features = (512 * 512) + self.handcrafted_dim
        self.fc = nn.Linear(in_features, num_classes)
        nn.init.kaiming_normal_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def set_backbone_trainable(self, flag: bool):
        for p in self.features.parameters():
            p.requires_grad = flag

    def extract_features(self, x):
        f = self.features(x)
        B, C, H, W = f.shape
        f = f.reshape(B, C, H * W).float()
        with torch.autocast(device_type=f.device.type, enabled=False):
            b = torch.bmm(f, f.transpose(1, 2)) / (H * W)
            b = b.reshape(B, C * C)
            b = torch.sign(b) * torch.sqrt(b.abs() + 1e-5)
            b = nn.functional.normalize(b, dim=1)
            return b

    def forward(self, x, handcrafted=None):
        b = self.extract_features(x)
        if self.handcrafted_dim > 0 and handcrafted is not None:
            h = nn.functional.normalize(handcrafted.float(), dim=1)
            # no second normalisation: the bilinear part stays identical to bcnn
            feat = torch.cat([b, h], dim=1)
        else:
            feat = b
        return self.fc(feat)


@register("bcnn_fusion")
def build_bcnn_fusion(num_classes, pretrained=True, handcrafted_dim=0, **_):
    return BCNNFusion(num_classes, pretrained=pretrained, handcrafted_dim=handcrafted_dim)