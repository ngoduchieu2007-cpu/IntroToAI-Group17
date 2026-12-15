"""ResNet-50 pretrained on ImageNet with a new 30-class head, and the input format it expects."""

from torch import nn
from torchvision import transforms as T
from torchvision.models import ResNet50_Weights, resnet50

IMAGE_SIZE = 224  # the standard ImageNet input size for ResNet-50
# ImageNet's per-channel mean and std. The pretrained weights expect inputs normalized exactly this way.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(num_classes, pretrained=True, dropout=0.2):
    """torchvision's ResNet-50. Its last layer (2048 -> 1000 ImageNet classes) is replaced by
    Dropout + Linear 2048 -> num_classes. Everything before it, the backbone, keeps the ImageNet weights.

    pretrained=False skips the ImageNet download, for loading our own trained checkpoint on top.
    """
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


def eval_transform():
    """web/preprocess.js repeats these steps in the browser for the web page."""
    return T.Compose([
        T.Resize(int(IMAGE_SIZE * 1.14)),  # short side to 255 px (about the usual 256 -> 224 ratio)
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),  # pixels to floats in [0, 1], shape 3 x 224 x 224
        T.Normalize(MEAN, STD),
    ])
