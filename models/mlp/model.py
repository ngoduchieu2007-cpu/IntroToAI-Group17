"""The MLP: a fully connected network on raw pixels, and the input format it expects."""

from torch import nn
from torchvision import transforms as T

IMAGE_SIZE = 64  # small on purpose: the first layer's size grows with the number of pixels
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class MLP(nn.Module):
    """64 x 64 x 3 pixels flattened into 12288 numbers, then 1024 -> 512 -> 30. Each hidden layer is Linear,
    BatchNorm, ReLU and Dropout.
    """

    def __init__(self, num_classes, image_size=IMAGE_SIZE, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * image_size * image_size, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def eval_transform():
    return T.Compose([
        T.Resize(int(IMAGE_SIZE * 1.14)),  # short side to 72 px (the usual 256 -> 224 ratio)
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),  # pixels to floats in [0, 1], shape 3 x 64 x 64
        T.Normalize(MEAN, STD),
    ])
