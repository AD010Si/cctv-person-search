"""Re-ID embedding network: backbone -> global average pool -> BNNeck -> (features, ID logits).

BNNeck (Luo et al., "Bag of Tricks", 2019): the triplet loss acts on the pooled feature, the ID classifier on its
batch-normalised version; at test time the normalised feature is used with cosine similarity. ResNet50's last
stride is set to 1 (a 256x128 crop then yields a 16x8 map instead of 8x4: more spatial detail, same weights).
"""
import torch
import torch.nn as nn
import torchvision


def backbone(name, pretrained=True):
    if name == "resnet50":
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.layer4[0].conv2.stride = (1, 1)
        m.layer4[0].downsample[0].stride = (1, 1)
        return nn.Sequential(*list(m.children())[:-2]), 2048
    if name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        m.layer4[0].conv1.stride = (1, 1)
        m.layer4[0].downsample[0].stride = (1, 1)
        return nn.Sequential(*list(m.children())[:-2]), 512
    if name == "mobilenetv3":
        m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        return m.features, 960
    raise ValueError(name)


class ReIDNet(nn.Module):
    def __init__(self, name="resnet50", num_classes=751, pretrained=True):
        super().__init__()
        self.body, dim = backbone(name, pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.bnneck = nn.BatchNorm1d(dim)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        self.dim = dim

    def forward(self, x):
        f = self.pool(self.body(x)).flatten(1)
        fb = self.bnneck(f)
        if self.training:
            return f, self.classifier(fb)
        return nn.functional.normalize(fb, dim=1)

    @torch.no_grad()
    def embed(self, x, flip=True):
        """L2-normalised embedding; flip=True averages the image and its mirror (standard test-time trick)."""
        self.eval()
        f = self(x)
        if flip:
            f = nn.functional.normalize(f + self(torch.flip(x, dims=[3])), dim=1)
        return f
