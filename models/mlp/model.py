"""The MLP: a fully connected network on raw pixels, and the input format it expects."""

from torch import nn
from torchvision import transforms as T

IMAGE_SIZE = 64
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class MLP(nn.Module):
    """64 x 64 x 3 pixels flattened into 12288 numbers, then 1024 -> 512 -> 30. Each hidden layer is Linear,
    BatchNorm, ReLU and Dropout.
    """

    def __init__(self, num_classes, image_size=IMAGE_SIZE, dropout=0.3, hidden=(1024, 512)):
        super().__init__()
        self.hidden = tuple(hidden)
        first, second = self.hidden
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * image_size * image_size, first),
            nn.BatchNorm1d(first),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(first, second),
            nn.BatchNorm1d(second),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(second, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def eval_transform():
    return T.Compose([
        T.Resize(int(IMAGE_SIZE * 1.14)),
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
