"""Synthetic fixtures verify behavior; they do not measure scientific accuracy."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from lineshape_ml.data import (Dataset, audit_data, load_dataset, load_metadata,
                               read_archive, unpack_array, validate_intensity)
from lineshape_ml.modeling import (IntensityTransform, duplicate_groups, predict,
                                   save_bundle, split_groups, train)
from lineshape_ml.features import FEATURE_NAMES, SpectrumFeatures, pack_spectra
from lineshape_ml.voigt import VoigtCalibration, VoigtFeatures
from scipy.special import voigt_profile


def make_data(directory):
    directory = Path(directory)
    index = np.arange(800)
    pairs = np.column_stack([10.0 ** (16 + index / 100), 10.0 ** (index / 200)])
    # Bad tail entries deliberately prove the discarded rows are never used.
    np.save(directory / "O6_He_NeTe_pairs.npy", np.vstack([pairs, np.full((200, 2), -1)]))
    x = np.linspace(1, 2, 12)
    for group in range(8):
        indices = index[group * 100:(group + 1) * 100]
        y = (1 + indices[:, None]) * np.exp(-((x[None, :] - 1.5) / 0.2) ** 2)
        np.savez_compressed(directory / f"firstlines_set{group + 1}.0.npz", intensity=y, x=x)
    return pairs, x


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_alignment_and_discarded_rows(self):
        pairs, x = make_data(self.root)
        data = load_dataset(self.root)
        self.assertEqual(data.intensity.shape, (800, 12))
        np.testing.assert_array_equal(data.labels["density"], pairs[:, 0])
        np.testing.assert_array_equal(data.labels["temperature"], pairs[:, 1])
        np.testing.assert_array_equal(data.axis, x)
        np.testing.assert_allclose(data.intensity[:, 0], (1 + np.arange(800)) * np.exp(-6.25))
        self.assertTrue(audit_data(self.root)["ready_to_train"])

    def test_empty_archives_fail_before_training(self):
        make_data(self.root)
        for path in self.root.glob("*.npz"):
            np.savez_compressed(path)
        audit = audit_data(self.root)
        self.assertFalse(audit["ready_to_train"])
        self.assertEqual(len(audit["errors"]), 8)
        self.assertTrue(all(entry["bytes"] == 22 for entry in audit["archives"]))
        with self.assertRaisesRegex(ValueError, "is empty"):
            load_dataset(self.root)

    def test_numeric_key_order(self):
        # Insertion and lexical ordering would both misalign these labels.
        path = self.root / "spectra.npz"
        np.savez_compressed(path, **{f"arr_{i}": np.full(8, i + 1.0) for i in reversed(range(100))})
        y, x, keys = read_archive(path)
        np.testing.assert_array_equal(y[:, 0], np.arange(1, 101))
        self.assertEqual(keys[10], "arr_10")
        self.assertIsNone(x)

    def test_packed_layouts(self):
        x = np.linspace(1, 2, 10)
        y = np.arange(1000).reshape(100, 10) + 1
        xy = np.stack([np.tile(x, (100, 1)), y], axis=-1)
        for array in (xy, xy.transpose(0, 2, 1)):
            actual, axis = unpack_array(array, 100)
            np.testing.assert_array_equal(actual, y)
            np.testing.assert_array_equal(axis, x)
        for array in (xy[0], xy[0].T):
            actual, axis = unpack_array(array, 1)
            np.testing.assert_array_equal(actual[0], y[0])
            np.testing.assert_array_equal(axis, x)

    def test_mismatched_grid_and_counts_are_rejected(self):
        _, x = make_data(self.root)
        path = self.root / "firstlines_set8.0.npz"
        np.savez_compressed(path, intensity=np.ones((100, 12)), x=x + 1)
        with self.assertRaisesRegex(ValueError, "different x grids"):
            load_dataset(self.root)
        np.savez_compressed(path, intensity=np.ones((99, 12)), x=x)
        with self.assertRaisesRegex(ValueError, "expected 100"):
            load_dataset(self.root)

    def test_parameter_shape_is_strict(self):
        make_data(self.root)
        np.save(self.root / "O6_He_NeTe_pairs.npy", np.ones((800, 2)))
        with self.assertRaisesRegex(ValueError, "1,000"):
            load_dataset(self.root)

    def make_updated_data(self):
        t = np.linspace(0.01, 1, 1000)
        pairs = np.column_stack([10 ** (16 + 8 * t), 10 ** (4 * t)])
        base = np.linspace(1, 2, 100)
        x = base[None, :] + t[:, None] * 0.01
        y = np.exp(-((base[None, :] - 1.5) / (0.1 + 0.1 * t[:, None])) ** 2)
        np.save(self.root / "O6_He_NeTe_pairs.npy", pairs)
        np.savez_compressed(self.root / "O6_He_lines_1000.npz", lines=np.stack([x, y], axis=1), ne_te=pairs)
        return pairs, x

    def test_updated_layout_uses_all_1000_pairs_and_variable_axes(self):
        pairs, x = self.make_updated_data()
        data = load_dataset(self.root)
        self.assertEqual(data.intensity.shape, (1000, 100))
        np.testing.assert_array_equal(data.axis, x)
        np.testing.assert_array_equal(data.labels["density"], pairs[:, 0])
        np.testing.assert_array_equal(data.labels["temperature"], pairs[:, 1])
        audit = audit_data(self.root)
        self.assertTrue(audit["ready_to_train"])
        self.assertEqual(audit["discarded_parameter_rows"], 0)
        self.assertTrue(audit["embedded_labels_match_external"])

    def test_updated_embedded_labels_catch_shuffling(self):
        pairs, _ = self.make_updated_data()
        np.save(self.root / "O6_He_NeTe_pairs.npy", pairs[::-1])
        with self.assertRaisesRegex(ValueError, "row-for-row"):
            load_dataset(self.root)

    def test_metadata_indices_and_joint_transition(self):
        path = self.root / "labels.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_index", "element", "charge_state", "n1", "n2"])
            writer.writeheader()
            for i in reversed(range(800)):
                writer.writerow(dict(sample_index=i, element="O" if i % 2 else "He",
                                     charge_state=i % 3, n1=2, n2=3 + i % 2))
        labels = load_metadata(path)
        self.assertEqual(labels["element"][0], "He")
        self.assertEqual(labels["transition"][1], "2,4")
        text = path.read_text().replace("799,O,1,2,4", "798,O,1,2,4")
        path.write_text(text)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            load_metadata(path)


class ModelingTests(unittest.TestCase):
    def synthetic_dataset(self):
        t = np.linspace(0.01, 1, 48)
        x = np.linspace(1, 2, 8)
        X = np.exp(-((x[None, :] - (1.3 + t[:, None] * 0.3)) / 0.2) ** 2) * (1 + t[:, None])
        return Dataset(X, x, {"density": 10 ** (16 + 3 * t), "temperature": 10 ** (0.5 + 2 * t),
                              "element": np.where(t < 0.5, "He", "O"),
                              "charge_state": np.repeat("6", len(t)),
                              "transition": np.where(t < 0.5, "2,3", "2,4")},
                       np.repeat(np.arange(8), 6), [str(i) for i in range(len(t))])

    def test_log_floor_is_finite_and_does_not_refit_on_inference(self):
        transform = IntensityTransform("log").fit(np.array([[0.0, 1.0, 10.0]]))
        floor = transform.floor_
        output = transform.transform(np.array([[0.0, 1e-200, 100.0]]))
        self.assertTrue(np.isfinite(output).all())
        self.assertEqual(transform.floor_, floor)
        self.assertEqual(output[0, 0], output[0, 1])

    def test_invalid_intensities_are_rejected(self):
        for row in ([0, 0, 0], [1, -1, 2], [1, np.nan, 2], [1, np.inf, 2]):
            with self.assertRaises(ValueError):
                validate_intensity(np.asarray([row]))

    def test_duplicate_and_archive_constraints(self):
        data = self.synthetic_dataset()
        data.intensity[7] = data.intensity[0]
        groups = duplicate_groups(data.intensity)
        self.assertEqual(groups[0], groups[7])
        archive_groups = split_groups(data, "archive")
        self.assertEqual(archive_groups[0], archive_groups[7])
        self.assertEqual(archive_groups[1], archive_groups[8])

    def test_training_holdout_and_serialization(self):
        data = self.synthetic_dataset()
        bundle, report = train(data, family="random_forest", trees=8, jobs=1, folds=2, progress=lambda _: None)
        development = set(report["development_indices"])
        test = set(report["test_indices"])
        self.assertFalse(development & test)
        self.assertEqual(development | test, set(range(48)))
        self.assertEqual(report["targets"]["charge_state"]["status"], "constant_label")
        # A meaningful, easy synthetic relationship should beat a constant prediction.
        metric = report["targets"]["density"]
        self.assertLess(metric["test_metrics"]["rmse_selection_space"],
                        metric["test_baseline_metrics"]["rmse_selection_space"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            save_bundle(bundle, path)
            restored = joblib.load(path)
            results = predict(restored, data.intensity[:2], data.axis)
        self.assertGreater(results[0]["density"]["value"], 0)
        self.assertEqual(results[0]["charge_state"], {"value": 6, "status": "constant_label"})
        self.assertIn(results[0]["transition"]["value"]["n2"], [3, 4])
        self.assertEqual(results[0]["magnetic_field"], {"value": None, "status": "missing_training_labels"})
        with self.assertRaisesRegex(ValueError, "training x grid"):
            predict(bundle, data.intensity[:1])
        with self.assertRaisesRegex(ValueError, "different x grids"):
            predict(bundle, data.intensity[:1], data.axis + 1)

    def test_auto_search_covers_alternatives_and_both_intensity_modes(self):
        data = self.synthetic_dataset()
        data.labels = {"density": data.labels["density"]}
        _, report = train(data, family="auto", trees=4, jobs=1, folds=2, progress=lambda _: None,
                          representations=("raw_linear", "raw_log", "peak_features", "combined_log"))
        labels = [entry["candidate"] for entry in report["targets"]["density"]["screening_rankings"]]
        for family in ("random_forest", "extra_trees", "svr", "ridge", "kernel_ridge"):
            self.assertTrue(any(label.startswith(family + "/raw_linear/") for label in labels))
            self.assertTrue(any(label.startswith(family + "/raw_log/") for label in labels))
        for family in ("neural_network", "hist_gradient_boosting"):
            self.assertTrue(any(label.startswith(family + "/peak_features/") for label in labels))

    def test_physical_width_and_shift_on_nonuniform_grid(self):
        x = np.sort(np.r_[np.linspace(-5, 5, 401), np.linspace(-1, 1, 402)])
        # Distinct grid samples are required; center is sampled twice otherwise.
        x = np.unique(x)
        sigma = 0.3
        y = np.exp(-x**2 / (2 * sigma**2))
        axes = np.stack([x + 500, x + 500.1])
        X = pack_spectra(np.stack([y, y]), axes)
        features = SpectrumFeatures().fit_transform(X)
        width = 10 ** features[0, FEATURE_NAMES.index("log_fwhm")]
        self.assertAlmostEqual(width, 2 * np.sqrt(2 * np.log(2)) * sigma, places=3)
        offset = FEATURE_NAMES.index("peak_center_offset")
        self.assertAlmostEqual(features[1, offset] - features[0, offset], 0.1, places=10)
        self.assertTrue(np.isfinite(features).all())

    def test_variable_grid_predictions_require_coordinates(self):
        data = self.synthetic_dataset()
        data.axis = data.axis[None, :] + np.linspace(0, 0.1, len(data.intensity))[:, None]
        data.labels = {"density": data.labels["density"]}
        bundle, _ = train(data, family="random_forest", trees=4, jobs=1, folds=2, progress=lambda _: None)
        results = predict(bundle, data.intensity[:2], data.axis[:2])
        self.assertEqual(len(results), 2)
        with self.assertRaisesRegex(ValueError, "wavelength coordinates"):
            predict(bundle, data.intensity[:2])

    def test_voigt_calibration_recovers_known_parameters_without_fixed_constants(self):
        x = np.linspace(-8, 8, 501)
        density = 10 ** np.linspace(18, 22, 30)
        sigma = np.linspace(0.03, 0.5, 30)[np.random.default_rng(42).permutation(30)]
        temperature = 12345 * sigma**2
        gamma = 0.083 + density * 1e-23 * (temperature / 100)**0.25
        y = np.asarray([1.7 * voigt_profile(x, s, g) for s, g in zip(sigma, gamma)])
        X = pack_spectra(y, x + 500)
        transformer = VoigtFeatures().fit(X[:24])
        F = transformer.transform(X)
        temperature_model = VoigtCalibration("temperature").fit(F[:24], np.log10(temperature[:24]))
        predicted = 10 ** temperature_model.predict(F[24:])
        np.testing.assert_allclose(predicted, temperature[24:], rtol=1e-6)
        density_model = VoigtCalibration("density").fit(F[:24], np.log10(density[:24]))
        predicted = 10 ** density_model.predict(F[24:])
        np.testing.assert_allclose(predicted, density[24:], rtol=0.001)
        # Different overall amplitudes do not change recovered line components.
        scaled = transformer.transform(pack_spectra(y[24:] * 3, x + 500))
        np.testing.assert_allclose(10 ** temperature_model.predict(scaled), temperature[24:], rtol=1e-6)

    def test_voigt_model_serialization_on_unseen_spectra(self):
        x = np.linspace(-8, 8, 301) + 500
        sigma = np.linspace(0.05, 0.8, 24)
        y = np.asarray([voigt_profile(x - 500, s, 0.1) for s in sigma])
        data = Dataset(y, x, {"temperature": 5432 * sigma**2}, np.zeros(len(y)), [str(i) for i in range(len(y))])
        bundle, report = train(data, family="auto", trees=4, jobs=1, folds=2, progress=lambda _: None,
                              representations=("voigt_features",))
        self.assertTrue(report["targets"]["temperature"]["selected"].startswith("voigt_calibration/"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            save_bundle(bundle, path)
            restored = joblib.load(path)
            new_sigma = 0.33
            spectrum = voigt_profile(x - 500, new_sigma, 0.1)[None, :]
            results = predict(restored, spectrum, x)
        self.assertAlmostEqual(results[0]["temperature"]["value"], 5432 * new_sigma**2, places=5)
        with self.assertRaisesRegex(ValueError, "Voigt profile domain"):
            # Two separated peaks violate the selected one-line fit model.
            spectrum = (voigt_profile(x - 498, 0.2, 0.1) + voigt_profile(x - 502, 0.2, 0.1))[None, :]
            predict(restored, spectrum, x)


class CLITests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "lineshape_ml", *map(str, args)],
                              capture_output=True, text=True)

    def test_train_and_predict_in_separate_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, x = make_data(root)
            output = root / "artifacts"
            result = self.run_cli("train", "--data-dir", root, "--output-dir", output,
                                  "--model", "random_forest", "--trees", 4, "--folds", 2, "--jobs", 1)
            self.assertEqual(result.returncode, 0, result.stderr)
            spectrum = root / "single.npy"
            np.save(spectrum, np.column_stack([x, 11 * np.exp(-((x - 1.5) / 0.2) ** 2)]))
            result = self.run_cli("predict", "--model", output / "model.joblib", "--input", spectrum)
            self.assertEqual(result.returncode, 0, result.stderr)
            values = json.loads(result.stdout)
            self.assertEqual(len(values), 1)
            self.assertEqual(values[0]["density"]["status"], "predicted")
            self.assertEqual(values[0]["element"]["status"], "missing_training_labels")

    def test_empty_input_never_writes_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_data(root)
            np.savez_compressed(root / "firstlines_set1.0.npz")
            output = root / "artifacts"
            result = self.run_cli("train", "--data-dir", root, "--output-dir", output)
            self.assertEqual(result.returncode, 2)
            self.assertIn("is empty", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
