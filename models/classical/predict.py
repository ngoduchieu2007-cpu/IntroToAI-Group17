"""Load the trained classical model and run it on images."""

import joblib
import numpy as np

from vnfood.config import CLASSES

from .features import ALL_FEATURES, IMAGE_SIZE, batch_features, extract_features, select_features
from .model import fitted_svm


class Predictor:
    def __init__(self, path, device=None):
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.meta = bundle["meta"]
        self.features = self.meta.get("features", ALL_FEATURES)
        self.columns = list(self.pipeline.classes_)
        self.size_hint = IMAGE_SIZE * 2
        self.path = path

    def _all_classes(self, probs):
        out = np.zeros((probs.shape[0], len(CLASSES)), dtype=np.float32)
        out[:, self.columns] = probs
        return out

    def probs(self, img):
        features = select_features(extract_features(img)[None], self.features)
        return self._all_classes(self.pipeline.predict_proba(features))[0]

    def probs_for_paths(self, paths, workers=-1, **_):
        return self.probs_for_features(batch_features(paths, n_jobs=workers or 1))

    def probs_for_features(self, features):
        features = select_features(features, self.features)
        return self._all_classes(self.pipeline.predict_proba(features))

    def param_count(self):
        """Numbers stored by the model: support vectors, their weights and the PCA matrix."""
        svc = fitted_svm(self.pipeline)
        pca = self.pipeline[1]
        return int(svc.support_vectors_.size + svc.dual_coef_.size + pca.components_.size)
