"""Fit line components and learn a calibration from labelled training spectra."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import voigt_profile
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .features import physical_summaries, validate_spectra

VOIGT_FEATURE_NAMES = ["log_voigt_sigma", "log_voigt_gamma", "log_voigt_amplitude",
                       "voigt_gamma", "log_voigt_relative_fit_rmse", "voigt_center_offset",
                       "log_voigt_center_distance", "log_gamma_distance_from_training_minimum"]


@lru_cache(maxsize=12)
def _fit_profiles(shape, raw):
    X = np.frombuffer(raw, dtype=np.float64).reshape(shape)
    summaries = physical_summaries(X)
    output = []
    for (x, y), summary in zip(X, summaries):
        center = summary[-2]
        width = 10 ** summary[2]
        # Work in relative wavelength to keep very small center displacements
        # well conditioned. No environmental labels enter this fit.
        relative_x = x - center
        unit = width
        xx = relative_x / unit
        positive_floor = max(y[y > 0].min() * 0.1, np.finfo(float).tiny)
        log_y = np.log(np.maximum(y, positive_floor))

        def residual(z):
            sigma, gamma, amplitude = np.exp(z[:3])
            estimated = amplitude / unit * voigt_profile(xx - z[3], sigma, gamma)
            return np.log(np.maximum(estimated, np.finfo(float).tiny)) - log_y

        initial = np.array([np.log(0.3), np.log(0.25), summary[0] * np.log(10), 0.0])
        fitted = least_squares(residual, initial,
            bounds=([-20, -25, -30, -1], [5, 5, 30, 1]),
            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=250)
        sigma, gamma = np.exp(fitted.x[:2]) * unit
        amplitude = np.exp(fitted.x[2])
        error = float(np.sqrt(np.mean(fitted.fun**2)))
        output.append([np.log10(sigma), np.log10(gamma), np.log10(amplitude), gamma,
                       np.log10(max(error, 1e-16)), center + unit * fitted.x[3]])
    return np.asarray(output)


def fitted_profiles(X):
    X = np.ascontiguousarray(validate_spectra(X), dtype=np.float64)
    return _fit_profiles(X.shape, X.tobytes()).copy()


class VoigtFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        profiles = fitted_profiles(X)
        self.center_floor_ = max(abs(np.spacing(profiles[:, 5].max())) * 64, np.finfo(float).eps)
        self.center_reference_ = profiles[:, 5].max() + self.center_floor_
        self.gamma_floor_ = max(abs(np.spacing(profiles[:, 3].min())) * 64, np.finfo(float).eps)
        self.gamma_reference_ = profiles[:, 3].min() - self.gamma_floor_
        return self

    def transform(self, X):
        check_is_fitted(self, "center_reference_")
        profiles = fitted_profiles(X)
        centers = profiles[:, 5] - self.center_reference_
        gamma_distance = np.log10(np.maximum(profiles[:, 3] - self.gamma_reference_, self.gamma_floor_))
        return np.column_stack([profiles[:, :5], centers,
                                np.log10(np.maximum(np.abs(centers), self.center_floor_)), gamma_distance])

    def get_feature_names_out(self, input_features=None):
        return np.asarray(VOIGT_FEATURE_NAMES, dtype=object)


class VoigtCalibration(RegressorMixin, BaseEstimator):
    """Learn log-target mappings; no hardcoded density/temperature physics constants."""

    def __init__(self, target="temperature", degree=1, kind="polynomial", smoothing=1e-6, include_center=False, nu=1.5):
        self.target = target
        self.degree = degree
        self.kind = kind
        self.smoothing = smoothing
        self.include_center = include_center
        self.nu = nu

    def _coordinates(self, X, baseline):
        excess = np.maximum(X[:, 3] - baseline, self.gamma_floor_)
        columns = [X[:, 0], np.log10(excess)]
        if self.include_center:
            columns.append(X[:, 6])
        return np.column_stack(columns)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if np.max(X[:, 4]) > np.log10(0.02):
            raise ValueError("Voigt calibration requires single-line profiles with relative fit RMSE below 2%.")
        if self.target == "temperature":
            self.model_ = make_pipeline(StandardScaler(), Ridge(alpha=1e-12)).fit(X[:, :1], y)
            return self
        gamma_min = float(X[:, 3].min())
        self.gamma_floor_ = max(abs(np.spacing(gamma_min)) * 64, np.finfo(float).eps)

        def solve(log_gap, keep=False):
            baseline = gamma_min - 10**log_gap
            model = make_pipeline(PolynomialFeatures(self.degree, include_bias=False),
                                  StandardScaler(), Ridge(alpha=1e-9))
            coordinates = self._coordinates(X, baseline)
            model.fit(coordinates, y)
            loss = float(np.mean((model.predict(coordinates) - y)**2))
            return (model, baseline) if keep else loss

        grid = np.linspace(np.log10(self.gamma_floor_), np.log10(gamma_min), 35)
        losses = [solve(value) for value in grid]
        best = int(np.argmin(losses))
        optimization = minimize_scalar(solve, method="bounded",
            bounds=(grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]),
            options={"xatol": 1e-10})
        self.model_, self.baseline_gamma_ = solve(optimization.x, keep=True)
        if self.kind in {"rbf", "gaussian_process"}:
            coordinates = self._coordinates(X, self.baseline_gamma_)
            self.scale_ = StandardScaler().fit(coordinates)
            if self.kind == "rbf":
                self.model_ = RBFInterpolator(self.scale_.transform(coordinates), y,
                    kernel="thin_plate_spline", smoothing=self.smoothing,
                    neighbors=min(64, len(X)))
            else:
                kernel = ConstantKernel(1.0, (0.01, 100)) * Matern(
                    length_scale=np.ones(coordinates.shape[1]), length_scale_bounds=(0.02, 20), nu=self.nu)
                self.model_ = GaussianProcessRegressor(kernel=kernel, alpha=1e-8, normalize_y=True,
                    random_state=42).fit(self.scale_.transform(coordinates), y)
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        X = np.asarray(X)
        if np.max(X[:, 4]) > np.log10(0.02):
            raise ValueError("Input is outside the fitted single-Voigt profile domain (fit RMSE exceeds 2%).")
        if self.target == "temperature":
            return self.model_.predict(X[:, :1])
        coordinates = self._coordinates(X, self.baseline_gamma_)
        if self.kind == "rbf":
            return self.model_(self.scale_.transform(coordinates))
        if self.kind == "gaussian_process":
            return self.model_.predict(self.scale_.transform(coordinates))
        return self.model_.predict(coordinates)


class VoigtForwardCalibration(RegressorMixin, BaseEstimator):
    """Learn how density changes the fitted line, then invert that learned map."""

    def __init__(self, include_center=False, smoothing=1e-6):
        self.include_center = include_center
        self.smoothing = smoothing

    def _observables(self, X):
        gamma_excess = np.log10(np.maximum(X[:, 3] - self.baseline_gamma_, self.gamma_floor_))
        return np.column_stack([gamma_excess, X[:, 6]]) if self.include_center else gamma_excess[:, None]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        calibration = VoigtCalibration("density", degree=3).fit(X, y)
        self.baseline_gamma_ = calibration.baseline_gamma_
        self.gamma_floor_ = calibration.gamma_floor_
        coordinates = np.column_stack([y, X[:, 0]])
        self.scale_ = StandardScaler().fit(coordinates)
        self.observable_scale_ = StandardScaler().fit(self._observables(X))
        self.model_ = RBFInterpolator(self.scale_.transform(coordinates),
            self.observable_scale_.transform(self._observables(X)),
            kernel="thin_plate_spline", smoothing=self.smoothing)
        self.density_range_ = (float(y.min()), float(y.max()))
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        X = np.asarray(X)
        if np.max(X[:, 4]) > np.log10(0.02):
            raise ValueError("Input is outside the fitted single-Voigt profile domain (fit RMSE exceeds 2%).")
        predictions = []
        grid = np.linspace(*self.density_range_, 41)
        observables = self.observable_scale_.transform(self._observables(X))
        for row, observable in zip(X, observables):
            coordinates = np.column_stack([grid, np.full(len(grid), row[0])])
            residual = self.model_(self.scale_.transform(coordinates)) - observable
            best = int(np.argmin(np.sum(residual**2, axis=1)))

            def objective(density):
                coordinate = self.scale_.transform([[density, row[0]]])
                return float(np.sum((self.model_(coordinate)[0] - observable)**2))

            fitted = minimize_scalar(objective, method="bounded",
                bounds=(grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)]),
                options={"xatol": 1e-8})
            predictions.append(float(fitted.x))
        return np.asarray(predictions)
