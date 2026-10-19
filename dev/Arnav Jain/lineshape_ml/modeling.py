"""Compare models on development folds, test once, then refit for inference."""

import hashlib
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.utils.validation import check_is_fitted

from .data import ALL_TARGETS, CLASSIFICATION_TARGETS, assert_same_axis, validate_intensity
from .features import FEATURE_NAMES, SpectrumFeatures, pack_spectra
from .voigt import VOIGT_FEATURE_NAMES, VoigtCalibration, VoigtFeatures, VoigtForwardCalibration

LOG_TARGETS = {"density", "temperature"}


class IntensityTransform(TransformerMixin, BaseEstimator):
    """Keep amplitudes; learn a positive log floor from each training fold only."""

    def __init__(self, mode="linear"):
        self.mode = mode

    def fit(self, X, y=None):
        X = validate_intensity(X)
        if self.mode not in {"linear", "log"}:
            raise ValueError("Intensity mode must be linear or log.")
        self.n_features_in_ = X.shape[1]
        positive = X[X > 0]
        self.floor_ = max(float(np.quantile(positive, 0.001)) * 0.1, np.finfo(float).tiny)
        return self

    def transform(self, X):
        check_is_fitted(self, "floor_")
        X = validate_intensity(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} intensity bins; found {X.shape[1]}.")
        return np.log10(np.maximum(X, self.floor_)) if self.mode == "log" else X


def target_space(name, values):
    return np.log10(values) if name in LOG_TARGETS else values


def original_space(name, values):
    return np.power(10.0, values) if name in LOG_TARGETS else values


def candidate_models(name, family="auto", trees=200, jobs=-1, seed=42, representations=None):
    classification = name in CLASSIFICATION_TARGETS
    result = []
    modes = representations or ("raw_linear", "raw_log", "peak_features", "combined_log")
    for mode in modes:
        if mode == "voigt_features":
            continue
        for forest_name, regressor, classifier in (
            ("random_forest", RandomForestRegressor, RandomForestClassifier),
            ("extra_trees", ExtraTreesRegressor, ExtraTreesClassifier),
        ):
            if family not in ("auto", forest_name):
                continue
            for leaf in (1, 3):
                cls = classifier if classification else regressor
                estimator = cls(n_estimators=trees, min_samples_leaf=leaf,
                                max_features=0.5, n_jobs=jobs, random_state=seed)
                result.append((f"{forest_name}/{mode}/leaf={leaf}",
                               Pipeline([("features", SpectrumFeatures(mode)), ("estimator", estimator)])))
        if family == "auto" and not classification:
            for strength in ((10.0, 100.0, 1000.0) if mode == "peak_features" else (100.0,)):
                for gamma in (("scale", 0.01) if mode == "peak_features" else ("scale",)):
                    svr = TransformedTargetRegressor(regressor=SVR(C=strength, epsilon=0.005, gamma=gamma),
                                                     transformer=StandardScaler())
                    result.append((f"svr/{mode}/C={strength:g}/gamma={gamma}", Pipeline([
                        ("features", SpectrumFeatures(mode)), ("scale", StandardScaler()), ("estimator", svr)])))
            for alpha in (0.0001, 1.0, 100.0):
                result.append((f"ridge/{mode}/alpha={alpha:g}", Pipeline([
                    ("features", SpectrumFeatures(mode)), ("scale", StandardScaler()),
                    ("estimator", Ridge(alpha=alpha))])))
            for alpha in (0.0001, 0.01):
                for gamma in ((0.01, 0.05) if mode == "peak_features" else (0.001,)):
                    krr = TransformedTargetRegressor(regressor=KernelRidge(alpha=alpha, gamma=gamma, kernel="rbf"),
                                                     transformer=StandardScaler())
                    result.append((f"kernel_ridge/{mode}/alpha={alpha:g}/gamma={gamma:g}", Pipeline([
                        ("features", SpectrumFeatures(mode)), ("scale", StandardScaler()), ("estimator", krr)])))
            if mode == "peak_features":
                for leaves in (15, 31):
                    result.append((f"hist_gradient_boosting/{mode}/leaves={leaves}", Pipeline([
                        ("features", SpectrumFeatures(mode)),
                        ("estimator", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                            max_leaf_nodes=leaves, l2_regularization=0.1, early_stopping=False, random_state=seed))])))
                for architecture, solver in (((32, 16), "lbfgs"), ((64, 32), "adam")):
                    nn = MLPRegressor(hidden_layer_sizes=architecture,
                        activation="tanh" if solver == "lbfgs" else "relu", solver=solver,
                        alpha=0.01, learning_rate_init=0.003, max_iter=1000,
                        early_stopping=solver == "adam", n_iter_no_change=60,
                        validation_fraction=0.15, tol=1e-5, random_state=seed)
                    scaled_nn = TransformedTargetRegressor(regressor=nn, transformer=StandardScaler())
                    result.append((f"neural_network/{mode}/{solver}/{architecture}", Pipeline([
                        ("features", SpectrumFeatures(mode)), ("scale", StandardScaler()), ("estimator", scaled_nn)])))
    if family == "auto" and name in LOG_TARGETS and (representations is None or "voigt_features" in representations):
        if name == "temperature":
            result.append(("voigt_calibration/voigt_features/polynomial/degree=1", Pipeline([
                ("features", VoigtFeatures()), ("estimator", VoigtCalibration(name))])))
        else:
            for degree in (1, 2, 3, 5):
                result.append((f"voigt_calibration/voigt_features/polynomial/degree={degree}", Pipeline([
                    ("features", VoigtFeatures()), ("estimator", VoigtCalibration(name, degree))])))
            for degree in (1, 3):
                result.append((f"voigt_calibration/voigt_features/rbf/degree={degree}", Pipeline([
                    ("features", VoigtFeatures()), ("estimator", VoigtCalibration(name, degree, "rbf"))])))
            for nu in (1.5, 2.5):
                result.append((f"voigt_calibration/voigt_features/gaussian_process/nu={nu}", Pipeline([
                    ("features", VoigtFeatures()),
                    ("estimator", VoigtCalibration(name, 3, "gaussian_process", nu=nu))])))
            for center in (False, True):
                result.append((f"voigt_forward/voigt_features/center={center}", Pipeline([
                    ("features", VoigtFeatures()), ("estimator", VoigtForwardCalibration(center))])))
    dummy = DummyClassifier(strategy="most_frequent") if classification else DummyRegressor(strategy="mean")
    result.append(("dummy_baseline", Pipeline([("features", SpectrumFeatures("raw_linear")), ("estimator", dummy)])))
    return result


def duplicate_groups(X):
    # Identical spectra never appear on both sides of a validation split.
    hashes = [hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in X]
    _, groups = np.unique(hashes, return_inverse=True)
    return groups


def split_groups(dataset, policy):
    duplicates = duplicate_groups(pack_spectra(dataset.intensity, dataset.axis))
    if policy == "random":
        return duplicates
    if policy != "archive":
        raise ValueError("Split policy must be random or archive.")
    # Merge archive groups linked by duplicate spectra, preserving both constraints.
    parent = {int(group): int(group) for group in np.unique(dataset.groups)}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    seen = {}
    for duplicate, archive in zip(duplicates, dataset.groups):
        archive = int(archive)
        if duplicate in seen:
            parent[find(archive)] = find(seen[duplicate])
        else:
            seen[duplicate] = archive
    return np.asarray([find(int(group)) for group in dataset.groups])


def regression_metrics(name, truth, prediction):
    space_truth = target_space(name, truth)
    space_prediction = target_space(name, prediction)
    result = {
        "mae_native_units": float(mean_absolute_error(truth, prediction)),
        "rmse_native_units": float(np.sqrt(np.mean((truth - prediction) ** 2))),
        "r2_native_units": float(r2_score(truth, prediction)),
        "selection_space": "log10" if name in LOG_TARGETS else "native",
        "rmse_selection_space": float(np.sqrt(np.mean((space_truth - space_prediction) ** 2))),
        "r2_selection_space": float(r2_score(space_truth, space_prediction)),
    }
    if name in LOG_TARGETS:
        percentage_errors = 100 * np.abs(prediction / truth - 1)
        result["median_absolute_percentage_error"] = float(np.median(percentage_errors))
        result["p90_absolute_percentage_error"] = float(np.quantile(percentage_errors, 0.9))
        result["fraction_within_10_percent"] = float(np.mean(percentage_errors <= 10))
        result["median_multiplicative_error"] = float(10 ** np.median(np.abs(space_prediction - space_truth)))
    return result


def classification_metrics(truth, prediction, training_labels):
    return {"accuracy": float(accuracy_score(truth, prediction)),
            "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
            "unseen_test_classes": sorted(set(truth) - set(training_labels))}


def train(dataset, family="auto", trees=200, jobs=-1, folds=5, seed=42,
          split="random", progress=print, representations=None, search_folds=3):
    if trees < 1 or folds < 2:
        raise ValueError("Use at least one tree and two validation folds.")
    X = pack_spectra(dataset.intensity, dataset.axis)
    groups = split_groups(dataset, split)
    if len(np.unique(groups)) < 4:
        raise ValueError("At least four independent groups are required for development and test splits.")
    development, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, groups=groups))
    fold_count = min(folds, len(np.unique(groups[development])))
    if fold_count < 2:
        raise ValueError("Not enough independent development groups for validation.")
    cv = list(GroupKFold(n_splits=fold_count).split(X[development], groups=groups[development]))
    screening_count = min(search_folds, fold_count)
    if screening_count < 2:
        raise ValueError("Use at least two search folds.")
    screening_cv = list(GroupKFold(n_splits=screening_count).split(X[development], groups=groups[development]))
    def cross_validate_candidate(model, transformed, cv_splits, classification):
        scores, convergence = [], []
        started = time.perf_counter()
        for fit_local, valid_local in cv_splits:
            fit_indices, valid_indices = development[fit_local], development[valid_local]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                fitted = clone(model).fit(X[fit_indices], transformed[fit_indices])
            convergence.extend(str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning))
            predicted = fitted.predict(X[valid_indices])
            score = (f1_score(transformed[valid_indices], predicted, average="macro", zero_division=0)
                     if classification else np.sqrt(np.mean((transformed[valid_indices] - predicted) ** 2)))
            if not np.isfinite(score):
                raise ValueError("Nonfinite validation score.")
            scores.append(float(score))
        return {"mean": float(np.mean(scores)), "std": float(np.std(scores)),
                "fold_scores": scores, "seconds": time.perf_counter() - started,
                "convergence_warnings": sorted(set(convergence))}
    report = {
        "seed": seed, "model_search": family, "trees": trees, "split_policy": split,
        "samples": len(X), "bins": X.shape[2], "development_samples": len(development),
        "test_samples": len(test), "cv_folds": fold_count,
        "screening_folds": screening_count, "source_sha256": dataset.provenance,
        "representations": list(representations or (("raw_linear", "raw_log", "peak_features", "combined_log", "voigt_features")
                                                     if family == "auto" else ("raw_linear", "raw_log", "peak_features", "combined_log"))),
        "physical_feature_names": FEATURE_NAMES,
        "voigt_feature_names": VOIGT_FEATURE_NAMES,
        "development_indices": development.tolist(), "test_indices": test.tolist(),
        "sample_ids": dataset.sample_ids, "targets": {},
        "missing_labels": [name for name in ALL_TARGETS if name not in dataset.labels],
        "notes": ["Each target selects its model and intensity mode using development CV only.",
                  "Test metrics describe a fit on development data; deployment models are refit on all samples.",
                  "Native units are inherited from supplied labels; physical units were not provided.",
                  "Results on synthetic spectra do not establish performance on noisy measured spectra.",
                  "Random splits measure interpolation; use --split archive if files identify independent batches.",
                  "Only exactly identical spectra including their x coordinates are automatically grouped.",
                  "Per-spectrum nonuniform x grids are preserved for physical features; raw spectra are interpolated using fold-fitted references.",
                  "Peak-center reference wavelengths and logarithmic distance floors are learned from training spectra, not assumed rest wavelengths.",
                  "Models are screened on development folds, then the best candidate per family and the top two overall are compared on full development CV."],
    }
    common_axis = dataset.axis is not None and dataset.axis.ndim == 1
    bundle = {"format_version": 2, "axis": dataset.axis if common_axis else None,
              "requires_axis": dataset.axis is not None, "bins": X.shape[2], "models": {},
              "evaluation_models": {},
              "constant_labels": {}, "missing_labels": report["missing_labels"],
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
              "training_ranges": {}, "label_units": "source file units (unspecified)"}
    for name in ALL_TARGETS:
        if name not in dataset.labels:
            continue
        y = dataset.labels[name]
        classification = name in CLASSIFICATION_TARGETS
        if classification and len(np.unique(y)) == 1:
            bundle["constant_labels"][name] = str(y[0])
            report["targets"][name] = {"status": "constant_label", "value": str(y[0]),
                                       "note": "Only one label is available; this is a dataset assumption, not learned discrimination."}
            continue
        transformed = target_space(name, y)
        candidates = candidate_models(name, family, min(trees, 80), jobs, seed, representations)
        screening, failed_candidates = [], []
        for label, model in candidates:
            try:
                entry = {"candidate": label, **cross_validate_candidate(model, transformed, screening_cv, classification)}
            except (ValueError, np.linalg.LinAlgError) as error:
                if not label.startswith("voigt_"):
                    raise
                failed_candidates.append({"candidate": label, "reason": str(error)})
                progress(f"{name}: skip {label}: {error}")
                continue
            screening.append(entry)
            progress(f"{name}: screen {label}: CV {'macro F1' if classification else 'RMSE'}={entry['mean']:.5g}")
        sort_key = lambda entry: -entry["mean"] if classification else entry["mean"]
        screening.sort(key=sort_key)
        finalists = set(entry["candidate"] for entry in screening[:2])
        families_seen = set()
        for entry in screening:
            model_family = entry["candidate"].split("/")[0]
            if model_family not in families_seen:
                finalists.add(entry["candidate"])
                families_seen.add(model_family)
        rankings, final_models = [], {}
        for label, model in candidates:
            if label not in finalists:
                continue
            model = clone(model)
            if label.startswith(("random_forest/", "extra_trees/")):
                model.set_params(estimator__n_estimators=trees)
            entry = {"candidate": label, **cross_validate_candidate(model, transformed, cv, classification)}
            rankings.append(entry)
            final_models[label] = model
            progress(f"{name}: final {label}: CV {'macro F1' if classification else 'RMSE'}={entry['mean']:.5g}")
        rankings.sort(key=sort_key)
        winner = rankings[0]["candidate"]
        estimator = final_models[winner]
        evaluation_model = clone(estimator).fit(X[development], transformed[development])
        test_predictions = original_space(name, evaluation_model.predict(X[test]))
        baseline = clone(dict(candidates)["dummy_baseline"]).fit(X[development], transformed[development])
        baseline_predictions = original_space(name, baseline.predict(X[test]))
        metrics = (classification_metrics(y[test], test_predictions, y[development]) if classification
                   else regression_metrics(name, y[test], test_predictions))
        baseline_metrics = (classification_metrics(y[test], baseline_predictions, y[development]) if classification
                            else regression_metrics(name, y[test], baseline_predictions))
        report["targets"][name] = {
            "status": "trained", "selected": winner,
            "cv_metric": "macro_f1 (higher is better)" if classification else "rmse (lower is better)",
            "target_transform": "log10" if name in LOG_TARGETS else "none", "cv_rankings": rankings,
            "screening_rankings": screening,
            "failed_candidates": failed_candidates,
            "test_metrics": metrics, "test_baseline_metrics": baseline_metrics,
            "test_truth": y[test].tolist(), "test_predictions": test_predictions.tolist(),
        }
        bundle["models"][name] = clone(estimator).fit(X, transformed)
        bundle["evaluation_models"][name] = evaluation_model
        if not classification:
            bundle["training_ranges"][name] = [float(np.min(y)), float(np.max(y))]
    bundle["report"] = report
    report["versions"] = bundle["versions"]
    return bundle, report


def predict(bundle, intensity, axis=None):
    intensity = validate_intensity(intensity)
    if bundle.get("format_version") not in (1, 2):
        raise ValueError("Unsupported model bundle format.")
    if intensity.shape[1] != bundle["bins"]:
        raise ValueError(f"Expected {bundle['bins']} bins, found {intensity.shape[1]}.")
    if bundle.get("requires_axis", bundle["axis"] is not None) and axis is None:
        raise ValueError("This model requires the training x grid or per-spectrum wavelength coordinates.")
    if bundle["axis"] is not None:
        if axis is None:
            raise ValueError("This model requires the training x grid. Supply an x array with the intensities.")
        assert_same_axis(bundle["axis"], np.asarray(axis, dtype=float))
    X = pack_spectra(intensity, axis) if bundle["format_version"] == 2 else intensity
    values = {name: original_space(name, model.predict(X)) for name, model in bundle["models"].items()}
    output = []
    for i in range(len(intensity)):
        row = {}
        for name in ALL_TARGETS:
            if name in bundle["constant_labels"]:
                value, status = bundle["constant_labels"][name], "constant_label"
            elif name in values:
                value, status = values[name][i], "predicted"
                value = str(value) if name in CLASSIFICATION_TARGETS else float(value)
            else:
                value, status = None, "missing_training_labels"
            if name == "transition" and value is not None:
                n1, n2 = map(int, value.split(","))
                value = {"n1": n1, "n2": n2}
            if name == "charge_state" and value is not None:
                value = int(value)
            row[name] = {"value": value, "status": status}
        row["units"] = bundle["label_units"]
        output.append(row)
    return output


def save_bundle(bundle, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
