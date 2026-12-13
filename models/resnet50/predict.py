"""Load the fine-tuned ResNet-50 and run it on images."""

import numpy as np
import torch

from vnfood.config import CLASSES
from vnfood.data import FoodDataset

from .model import IMAGE_SIZE, build_model, eval_transform


class Predictor:
    def __init__(self, path, device="cpu"):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        self.device = torch.device(device)
        self.model = build_model(len(CLASSES), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(self.device)
        self.transform = eval_transform()
        self.size_hint = IMAGE_SIZE * 2
        self.path = path

    def probs(self, img):
        x = self.transform(img)[None].to(self.device)
        with torch.inference_mode():
            return torch.softmax(self.model(x).float(), dim=1)[0].cpu().numpy()

    def probs_for_paths(self, paths, batch_size=64, workers=4):
        data = FoodDataset([(p, 0) for p in paths], self.transform, self.size_hint)
        loader = torch.utils.data.DataLoader(data, batch_size=batch_size, num_workers=workers)
        out = []
        with torch.inference_mode():
            for x, _ in loader:
                out.append(torch.softmax(self.model(x.to(self.device)).float(), dim=1).cpu().numpy())
        return np.concatenate(out)

    def param_count(self):
        return sum(p.numel() for p in self.model.parameters())
