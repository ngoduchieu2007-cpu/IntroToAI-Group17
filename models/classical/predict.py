"""Load the trained classical model and run it on images."""

import joblib
import numpy as np

from vnfood.config import CLASSES

from .features import IMAGE_SIZE, batch_features, extract_features
from .model import fitted_svm


class Predictor:
    def __init__(self, path, device=None):
        # device is accepted for the same interface as the other models; scikit-learn runs on the CPU.
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.meta = bundle["meta"]
        self.columns = list(self.pipeline.classes_)
        self.size_hint = IMAGE_SIZE * 2
        self.path = path

    def _all_classes(self, probs):
        # predict_proba has one column per class seen in training; place them among all 30.
        out = np.zeros((probs.shape[0], len(CLASSES)), dtype=np.float32)
        out[:, self.columns] = probs
        return out

    def probs(self, img):
        return self._all_classes(self.pipeline.predict_proba(extract_features(img)[None]))[0]

    def probs_for_paths(self, paths, **_):
        return self._all_classes(self.pipeline.predict_proba(batch_features(paths)))

    def param_count(self):
        """Numbers stored by the model: support vectors, their weights and the PCA matrix."""
        svc = fitted_svm(self.pipeline)
        pca = self.pipeline[1]
        return int(svc.support_vectors_.size + svc.dual_coef_.size + pca.components_.size)
