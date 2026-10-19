"""Load spectra in numeric archive order and validate their label alignment."""

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "ml_lineshapes_fri26"
SAMPLE_COUNT = 800
ARCHIVE_COUNT = 8
PER_ARCHIVE = 100
REGRESSION_TARGETS = ("density", "temperature", "magnetic_field", "redshift")
CLASSIFICATION_TARGETS = ("element", "charge_state", "transition")
ALL_TARGETS = REGRESSION_TARGETS + CLASSIFICATION_TARGETS


@dataclass
class Dataset:
    intensity: np.ndarray
    axis: np.ndarray | None
    labels: dict[str, np.ndarray]
    groups: np.ndarray
    sample_ids: list[str]
    provenance: dict | None = None


def natural_key(value):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(value))]


def archives_in_order(directory):
    directory = Path(directory)
    updated = directory / "O6_He_lines_1000.npz"
    if updated.exists():
        return [updated]
    paths = []
    for path in directory.glob("firstlines_set*.npz"):
        match = re.fullmatch(r"firstlines_set(\d+(?:\.\d+)?)\.npz", path.name)
        if match is None:
            raise ValueError(f"Unrecognized archive name: {path.name}")
        paths.append((float(match[1]), path))
    paths.sort(key=lambda pair: pair[0])
    if [number for number, _ in paths] != list(range(1, ARCHIVE_COUNT + 1)):
        raise ValueError("Expected exactly firstlines_set1.0.npz through firstlines_set8.0.npz.")
    return [path for _, path in paths]


def load_pairs(directory, sample_count=SAMPLE_COUNT):
    pairs = np.load(Path(directory) / "O6_He_NeTe_pairs.npy", allow_pickle=False)
    if pairs.shape != (1000, 2):
        raise ValueError(f"Expected 1,000 (density, temperature) pairs; found {pairs.shape}.")
    # Updated archive uses all 1,000 rows; only the legacy layout discards 200.
    pairs = np.asarray(pairs[:sample_count], dtype=float)
    if not np.isfinite(pairs).all() or (pairs <= 0).any():
        raise ValueError(f"The first {sample_count} density/temperature pairs must be finite and positive.")
    return pairs


def validate_intensity(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 3:
        raise ValueError("Intensity must have shape (samples, bins), with at least three bins.")
    if not np.isfinite(values).all():
        raise ValueError("Intensity contains NaN or infinity.")
    if (values < 0).any():
        raise ValueError("Intensity must be nonnegative; negative noisy measurements need a specified treatment.")
    if np.any(np.max(values, axis=1) <= 0):
        raise ValueError("An all-zero spectrum contains no lineshape information.")
    return values


def validate_axis(axis, samples, bins):
    axis = np.asarray(axis, dtype=float)
    if axis.shape == (samples, bins):
        if np.array_equal(axis, np.broadcast_to(axis[0], axis.shape)):
            axis = axis[0]
    if axis.shape not in {(bins,), (samples, bins)} or not np.isfinite(axis).all():
        raise ValueError("The x axis must be finite and match the intensity bins.")
    if not np.all(np.diff(axis, axis=-1) > 0):
        raise ValueError("The x axis must be strictly increasing.")
    return axis


def unpack_array(array, expected):
    """Interpret one batch array, or a single spectrum stored under one key."""
    array = np.asarray(array)
    axis = None
    if array.ndim == 1 and expected == 1:
        intensity = array[None, :]
    elif array.ndim == 2 and expected == 1 and array.shape[1] == 2:
        axis, intensity = array[:, 0], array[:, 1][None, :]
    elif array.ndim == 2 and expected == 1 and array.shape[0] == 2:
        axis, intensity = array[0], array[1][None, :]
    elif array.ndim == 2 and array.shape[0] == expected:
        intensity = array
    elif array.ndim == 3 and array.shape[0] == expected and array.shape[-1] == 2:
        axis, intensity = array[:, :, 0], array[:, :, 1]
    elif array.ndim == 3 and array.shape[:2] == (expected, 2):
        axis, intensity = array[:, 0, :], array[:, 1, :]
    else:
        raise ValueError(f"Unsupported spectrum shape {array.shape} for {expected} samples.")
    intensity = validate_intensity(intensity)
    if axis is not None:
        axis = validate_axis(axis, *intensity.shape)
    return intensity, axis


def read_archive(path, expected=PER_ARCHIVE):
    """Accept named intensity/x arrays, a batch array, or one array per spectrum."""
    with np.load(path, allow_pickle=False) as archive:
        keys = archive.files
        if not keys:
            raise ValueError(f"{Path(path).name} is empty (no arrays). Replace it with a populated archive.")
        if "lines" in keys:
            if set(keys) - {"lines", "ne_te"}:
                raise ValueError(f"{Path(path).name}: unexpected arrays alongside lines.")
            intensity, axis = unpack_array(archive["lines"], expected)
            return intensity, axis, [f"lines[{i}]" for i in range(expected)]
        y_keys = [key for key in ("intensity", "intensities", "y") if key in keys]
        x_keys = [key for key in ("x", "wavelength", "frequency", "energy") if key in keys]
        if y_keys:
            if len(y_keys) != 1 or len(x_keys) > 1 or set(keys) != set(y_keys + x_keys):
                raise ValueError(f"{Path(path).name}: ambiguous arrays; use just intensity and optional x.")
            intensity = validate_intensity(archive[y_keys[0]])
            if intensity.shape[0] != expected:
                raise ValueError(f"{Path(path).name}: expected {expected} spectra, found {intensity.shape[0]}.")
            axis = validate_axis(archive[x_keys[0]], *intensity.shape) if x_keys else None
            return intensity, axis, [str(i) for i in range(expected)]
        if len(keys) == 1:
            intensity, axis = unpack_array(archive[keys[0]], expected)
            return intensity, axis, [f"{keys[0]}[{i}]" for i in range(expected)]
        if len(keys) != expected:
            raise ValueError(f"{Path(path).name}: expected one batch array or {expected} spectrum arrays, found {len(keys)}.")
        keys = sorted(keys, key=natural_key)
        spectra = [unpack_array(archive[key], 1) for key in keys]
        reference = spectra[0][1]
        for intensity, axis in spectra:
            if intensity.shape[1] != spectra[0][0].shape[1]:
                raise ValueError("Spectrum bin counts differ inside an archive.")
            assert_same_axis(reference, axis)
        return np.concatenate([item[0] for item in spectra]), reference, keys


def assert_same_axis(reference, axis):
    if (reference is None) != (axis is None):
        raise ValueError("Cannot mix spectra with and without an x axis.")
    if reference is not None and (reference.shape != axis.shape or not np.allclose(reference, axis, rtol=1e-10, atol=0)):
        raise ValueError("Spectra use different x grids. Resample to a common grid before training.")


def load_metadata(path, sample_count=SAMPLE_COUNT):
    """Explicit sample indices prevent a silently shuffled supplementary label file."""
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        rows = list(reader)
    allowed = {"sample_index", "magnetic_field", "redshift", "element", "charge_state", "n1", "n2"}
    if "sample_index" not in fields or fields - allowed:
        raise ValueError(f"Metadata needs sample_index and only these optional columns: {sorted(allowed - {'sample_index'})}.")
    if len(rows) != sample_count:
        raise ValueError(f"Supplementary metadata must contain exactly {sample_count} rows.")
    indexed = {int(row["sample_index"]): row for row in rows}
    if len(indexed) != sample_count or set(indexed) != set(range(sample_count)):
        raise ValueError(f"Metadata sample_index must contain each index 0 through {sample_count - 1} exactly once.")
    rows = [indexed[i] for i in range(sample_count)]
    result = {}
    for name in fields - {"sample_index", "n1", "n2"}:
        values = [row[name].strip() for row in rows]
        if not all(values):
            raise ValueError(f"Metadata column {name} has missing labels.")
        if name in REGRESSION_TARGETS:
            values = np.asarray(values, dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Metadata column {name} contains nonfinite labels.")
        elif name == "charge_state":
            numbers = np.asarray(values, dtype=float)
            if not np.isfinite(numbers).all() or (numbers < 0).any() or (numbers != np.floor(numbers)).any():
                raise ValueError("Charge states must be nonnegative integers.")
            values = numbers.astype(int).astype(str)
        result[name] = np.asarray(values)
    if bool("n1" in fields) != bool("n2" in fields):
        raise ValueError("Provide both n1 and n2 for transition labels.")
    if "n1" in fields:
        transitions = []
        for row in rows:
            n1, n2 = int(row["n1"]), int(row["n2"])
            if n1 <= 0 or n2 <= 0 or n1 == n2:
                raise ValueError("Transition n1 and n2 must be distinct positive integers.")
            transitions.append(f"{n1},{n2}")
        # Learn the pair jointly so inference cannot invent an unseen n1/n2 combination.
        result["transition"] = np.asarray(transitions)
    return result


def load_dataset(directory=DEFAULT_DATA, metadata=None):
    paths = archives_in_order(directory)
    updated = len(paths) == 1
    sample_count = 1000 if updated else SAMPLE_COUNT
    pairs = load_pairs(directory, sample_count)
    blocks, groups, sample_ids = [], [], []
    reference = None
    for i, path in enumerate(paths):
        intensity, axis, keys = read_archive(path, sample_count if updated else PER_ARCHIVE)
        if updated:
            with np.load(path, allow_pickle=False) as archive:
                if "ne_te" in archive.files and not np.array_equal(archive["ne_te"], pairs):
                    raise ValueError("Embedded ne_te labels do not match the external parameter file row-for-row.")
        if i:
            assert_same_axis(reference, axis)
            if intensity.shape[1] != blocks[0].shape[1]:
                raise ValueError("Bin counts differ across archives.")
        else:
            reference = axis
        blocks.append(intensity)
        groups.extend([i] * len(intensity))
        sample_ids.extend([f"{path.name}:{key}" for key in keys])
    labels = {"density": pairs[:, 0], "temperature": pairs[:, 1]}
    if metadata is not None:
        labels.update(load_metadata(metadata, sample_count))
    source_paths = paths + [Path(directory) / "O6_He_NeTe_pairs.npy"]
    if metadata is not None:
        source_paths.append(Path(metadata))
    provenance = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    return Dataset(np.concatenate(blocks), reference, labels, np.asarray(groups), sample_ids, provenance)


def audit_data(directory=DEFAULT_DATA):
    """Record actual data availability even when training cannot start."""
    directory = Path(directory)
    updated = (directory / "O6_He_lines_1000.npz").exists()
    sample_count = 1000 if updated else SAMPLE_COUNT
    report = {"data_directory": str(directory.resolve()), "expected_spectra": sample_count,
              "discarded_parameter_rows": 1000 - sample_count, "archives": [], "errors": []}
    try:
        pairs = load_pairs(directory, sample_count)
        report["parameters"] = {"source_rows": 1000, "used_rows": sample_count,
                                "column_order": ["density", "temperature"],
                                "minimum": pairs.min(axis=0).tolist(), "maximum": pairs.max(axis=0).tolist(),
                                "units": "Not provided; outputs use the source file's units."}
    except (ValueError, OSError) as error:
        report["errors"].append(str(error))
    try:
        paths = archives_in_order(directory)
    except ValueError as error:
        report["errors"].append(str(error))
        paths = sorted(directory.glob("firstlines_set*.npz"), key=natural_key)
    for path in paths:
        entry = {"file": path.name, "bytes": path.stat().st_size}
        try:
            with np.load(path, allow_pickle=False) as archive:
                entry["arrays"] = {key: list(archive[key].shape) for key in archive.files}
            intensity, axis, _ = read_archive(path, sample_count if updated else PER_ARCHIVE)
            entry.update(samples=len(intensity), bins=intensity.shape[1], has_x_axis=axis is not None)
            if axis is not None:
                entry["per_spectrum_x_grid"] = axis.ndim == 2
                entry["x_range"] = [float(axis.min()), float(axis.max())]
                entry["x_units"] = "Not specified in the archive."
        except (ValueError, OSError) as error:
            entry["error"] = str(error)
            report["errors"].append(str(error))
        report["archives"].append(entry)
    if not report["errors"]:
        try:
            dataset = load_dataset(directory)
            report["source_sha256"] = dataset.provenance
            if updated:
                report["embedded_labels_match_external"] = True
        except (ValueError, OSError) as error:
            report["errors"].append(str(error))
    report["ready_to_train"] = not report["errors"]
    report["available_labels"] = ["density", "temperature"] if "parameters" in report else []
    report["missing_labels"] = list(ALL_TARGETS[2:])
    return report
