"""The CNN: a five-block convolutional network trained from scratch, and the input format it expects."""

from torch import nn
from torchvision import transforms as T

IMAGE_SIZE = 128
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def conv_block(cin, cout):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU. Keeps the height and width."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),  # no bias: BatchNorm right after adds its own
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Five conv blocks (32 to 512 channels), each followed by 2x2 max pooling, then global average pooling,
    dropout and a linear layer to the 30 dishes.
    """

    def __init__(self, num_classes, channels=(32, 64, 128, 256, 512), dropout=0.3):
        super().__init__()
        layers, cin = [], 3
        for cout in channels:
            layers += [conv_block(cin, cout), nn.MaxPool2d(2)]
            cin = cout
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        return self.head(self.features(x))


def eval_transform():
    return T.Compose([
        T.Resize(int(IMAGE_SIZE * 1.14)),  # short side to 145 px (the usual 256 -> 224 ratio)
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),  # pixels to floats in [0, 1], shape 3 x 128 x 128
        T.Normalize(MEAN, STD),
    ])
