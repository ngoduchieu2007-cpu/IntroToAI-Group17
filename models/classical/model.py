"""The classifier on top of the features: StandardScaler, then PCA, then an RBF SVM."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PCA_COMPONENTS = 256  # 2128 feature dimensions are reduced to this many
SVM_C = 10.0


def build_classifier(n_samples, pca_components=PCA_COMPONENTS, C=SVM_C):
    """StandardScaler, PCA and an RBF SVM with balanced class weights, with Platt scaling on 5 folds for probabilities."""
    svm = SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced", random_state=0)
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=min(pca_components, n_samples - 1), random_state=0),
        CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False),
    )


def fitted_svm(pipeline):
    """The SVC inside a fitted pipeline, for counting its support vectors."""
    return pipeline[-1].calibrated_classifiers_[0].estimator
