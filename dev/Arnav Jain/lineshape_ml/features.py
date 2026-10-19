"""Wavelength-aware preprocessing and reproducible physical lineshape summaries."""

from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import find_peaks, peak_widths
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .data import validate_axis, validate_intensity

FEATURE_NAMES = [
    "log_area", "log_peak_height", "log_fwhm", "log_width_at_10_percent",
    "log_width_at_90_percent", "log_equivalent_width", "log_weighted_std",
    "log_interquartile_width", "log_90_percent_mass_width", "skewness", "kurtosis",
    "peak_count", "second_peak_relative_height", "third_peak_relative_height",
    "second_peak_offset", "third_peak_offset", "peak_center_offset",
    "log_peak_center_distance", "peak_center_direction", "centroid_offset",
    "log_centroid_distance", "centroid_direction",
]


def pack_spectra(intensity, axis):
    intensity = validate_intensity(intensity)
    if axis is None:
        axis = np.arange(intensity.shape[1], dtype=float)
    axis = validate_axis(axis, *intensity.shape)
    if axis.ndim == 1:
        axis = np.broadcast_to(axis, intensity.shape)
    return np.stack([axis, intensity], axis=1)


def validate_spectra(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError("Expected (samples, 2, bins): wavelength and linear intensity.")
    validate_intensity(X[:, 1])
    validate_axis(X[:, 0], X.shape[0], X.shape[2])
    return X


@lru_cache(maxsize=12)
def _summaries_cached(shape, raw):
    """Cache label-independent extraction shared by models and validation folds."""
    X = np.frombuffer(raw, dtype=np.float64).reshape(shape)
    rows = []
    for x, y in X:
        height = float(y.max())
        area = float(trapezoid(y, x))
        peaks, _ = find_peaks(y, prominence=0.01 * height)
        if not len(peaks):
            # A maximum at the boundary has no observed width on both sides.
            raise ValueError("Spectrum has no interior peak; cover the complete line before inference.")
        peaks = peaks[np.argsort(y[peaks])[::-1]]
        dominant = int(peaks[0])
        widths = []
        half_center = None
        for fraction in (0.5, 0.9, 0.1):
            _, _, left, right = peak_widths(y, [dominant], rel_height=fraction)
            lo, hi = np.interp([left[0], right[0]], np.arange(len(x)), x)
            widths.append(max(float(hi - lo), np.finfo(float).tiny))
            if fraction == 0.5:
                half_center = float((lo + hi) / 2)
        # Integrals use the nonuniform wavelength spacing, not equal bin weights.
        centroid = float(trapezoid(x * y, x) / area)
        delta = x - centroid
        variance = float(trapezoid(delta**2 * y, x) / area)
        std = max(np.sqrt(variance), np.finfo(float).tiny)
        skew = float(trapezoid(delta**3 * y, x) / area / std**3)
        kurtosis = float(trapezoid(delta**4 * y, x) / area / std**4)
        cdf = cumulative_trapezoid(y, x, initial=0) / area
        q05, q25, q75, q95 = np.interp([0.05, 0.25, 0.75, 0.95], cdf, x)
        positive = [area, height, *widths, area / height, std, q75 - q25, q95 - q05]
        relative = [float(y[peaks[j]] / height) if len(peaks) > j else 0.0 for j in (1, 2)]
        offsets = [float(x[peaks[j]] - half_center) if len(peaks) > j else 0.0 for j in (1, 2)]
        rows.append([*np.log10(np.maximum(positive, np.finfo(float).tiny)), skew, kurtosis,
                     float(len(peaks)), *relative, *offsets, half_center, centroid])
    return np.asarray(rows)


def physical_summaries(X):
    X = np.ascontiguousarray(validate_spectra(X), dtype=np.float64)
    return _summaries_cached(X.shape, X.tobytes()).copy()


class SpectrumFeatures(TransformerMixin, BaseEstimator):
    """Fit references on training data; preserve position, width, and peak ratios."""

    def __init__(self, mode="peak_features"):
        self.mode = mode

    def fit(self, X, y=None):
        X = validate_spectra(X)
        if self.mode not in {"raw_linear", "raw_log", "peak_features", "combined_linear", "combined_log"}:
            raise ValueError(f"Unknown representation: {self.mode}")
        self.n_features_in_ = X.shape[2]
        self.reference_axis_ = np.median(X[:, 0], axis=0)
        positives = X[:, 1][X[:, 1] > 0]
        self.floor_ = max(float(np.quantile(positives, 0.001)) * 0.1, np.finfo(float).tiny)
        summary = physical_summaries(X)
        # Unsupplied rest wavelengths are not hardcoded. Training-derived upper
        # envelope references provide useful log scales for very small shifts.
        self.reference_centers_ = np.max(summary[:, -2:], axis=0)
        self.coordinate_floor_ = np.maximum(np.abs(np.spacing(self.reference_centers_)) * 64,
                                             np.finfo(float).eps)
        self.reference_centers_ += self.coordinate_floor_
        return self

    def transform(self, X):
        check_is_fitted(self, "reference_axis_")
        X = validate_spectra(X)
        summary = physical_summaries(X)
        coordinates = summary[:, -2:]
        offsets = coordinates - self.reference_centers_
        distances = np.log10(np.maximum(np.abs(offsets), self.coordinate_floor_))
        features = np.column_stack([summary[:, :-2], offsets[:, 0], distances[:, 0],
                                    np.sign(offsets[:, 0]), offsets[:, 1], distances[:, 1],
                                    np.sign(offsets[:, 1])])
        if self.mode == "peak_features":
            return features
        # Regrid raw spectra to a shared absolute coordinate system. Interpolation
        # references are learned only from this fold's training spectra.
        raw = np.asarray([np.interp(self.reference_axis_, x, y, left=0, right=0) for x, y in X])
        if self.mode in {"raw_log", "combined_log"}:
            raw = np.log10(np.maximum(raw, self.floor_))
        return np.column_stack([raw, features]) if self.mode.startswith("combined") else raw

    def get_feature_names_out(self, input_features=None):
        if self.mode == "peak_features":
            return np.asarray(FEATURE_NAMES, dtype=object)
        names = [f"intensity_{i}" for i in range(len(self.reference_axis_))]
        return np.asarray(names + (FEATURE_NAMES if self.mode.startswith("combined") else []), dtype=object)
