"""The classifier on top of the features: StandardScaler, then PCA, then an RBF SVM."""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PCA_COMPONENTS = 128
SVM_C = 100.0


def build_preprocessor(n_samples, pca_components, seed):
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=min(pca_components, n_samples - 1), random_state=seed),
    )


def build_svm(C, seed, gamma="scale", jobs=None, cache_size=200, cv=5):
    svm = SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced", random_state=seed, cache_size=cache_size)
    return CalibratedClassifierCV(svm, method="sigmoid", cv=cv, ensemble=False, n_jobs=jobs)


def fit_classifier(x, y, pca_components=PCA_COMPONENTS, C=SVM_C, gamma_factor=1.0, seed=0):
    """Fit StandardScaler, PCA and a calibrated RBF SVM, as the study does.

    The kernel width is gamma = gamma_factor / (k * Var(u)) on the k PCA outputs u of the training images, and the
    probabilities come from sigmoid calibration on five stratified folds shuffled with the seed.
    """
    preprocess = build_preprocessor(len(x), pca_components, seed)
    u = preprocess.fit_transform(x)
    gamma = gamma_factor / (u.shape[1] * float(u.var(dtype=np.float64)))
    svm = build_svm(C, seed, gamma=gamma, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    svm.fit(u, y)
    return make_pipeline(*[step for _, step in preprocess.steps], svm)


def fitted_svm(pipeline):
    """The SVC inside a fitted pipeline, for counting its support vectors."""
    return pipeline[-1].calibrated_classifiers_[0].estimator
