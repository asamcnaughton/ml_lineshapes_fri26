# Lineshape inference

Implementation lives in `dev/Arnav Jain`; original input files in
`dev/ml_lineshapes_fri26` are read without modification.

## Updated data

The October 13, 2026 update contains:

- `O6_He_lines_1000.npz`: `lines` has shape `(1000, 2, 500)`. Channel 0 is
  wavelength and channel 1 is linear intensity. The archive also contains
  `ne_te` with shape `(1000, 2)`.
- `O6_He_NeTe_pairs.npy`: the updated external density/temperature labels,
  shape `(1000, 2)`. They exactly match `ne_te` row-for-row.
- **All 1,000 spectra and parameter rows are now used. No rows are discarded.**

Each spectrum has a strictly increasing, nonuniform wavelength grid. The grids
are shifted relative to each other, so discarding their coordinates loses useful
information. The loader preserves every spectrum's original grid, verifies
embedded/external labels, and records input SHA-256 hashes. `data_audit.json`
contains the current validation result. Physical units were not supplied;
predictions inherit the labels' original units.

The eight-file legacy format is still supported when the updated archive is
absent. Only that legacy 800-spectrum layout uses the first 800 of 1,000 pairs.

## Results on the updated data

The best tested pipeline fits a Voigt profile, then applies separate learned
calibrations: a radial basis interpolator for density and a linear calibration
of log Gaussian width for temperature. Selected using development data, these
models achieved the following results on 200 held-out spectra:

| Target | Median absolute percentage error | 90th-percentile error | Log-space R² |
| --- | --- | --- | --- |
| Density | 5.76% | 19.41% | 0.99728 |
| Temperature | <0.001% | <0.001% | 1.00000 |

76% of density predictions were within 10% of the supplied values. Temperature
was recovered to numerical precision for this noiseless simulation family.
Neither result is an accuracy claim for measured spectra.

For comparison, density development-CV log10 RMSE was 0.118 for the selected
fit-based model, 0.260 for the best screened random forest finalist, and 0.504
for the best screened neural-network finalist. Temperature scores were
approximately `1.15e-14`, `0.181`, and `0.155`, respectively. These comparisons
use development CV rather than test outcomes to choose the final models.
The search screened 62 density configurations and 53 temperature configurations.
Complete results are in `artifacts/metrics.json`, `artifacts/benchmark.csv`, and
`artifacts/evaluation.png`.

## Models and selection

The automatic search compares random forests, Extra Trees, gradient boosting,
RBF support-vector regression, kernel ridge regression, ridge regression, small
neural networks, and a constant baseline. It tests linear intensity, log intensity,
22 peak/shape features, and log intensity augmented with those features.
Raw spectra are interpolated onto a reference grid learned from the training
fold; physical features are extracted directly on each native grid.

The data also supports a more specialized candidate: **fit a Voigt profile, then
learn a calibration from its components to density and temperature**. Voigt
profiles contain a Gaussian width, Lorentzian width, center, and amplitude. On
inspected development spectra, the fitted profiles reproduce the supplied
intensities to near numerical precision. The fitting step uses only wavelengths
and intensities, never `ne_te` or the external labels.

Temperature calibration learns a linear relationship between log Gaussian width
and log temperature. Density candidates learn a natural-width baseline plus a
polynomial, radial basis interpolator, or Gaussian-process mapping. An additional
candidate learns a forward density-to-line mapping and numerically inverts it.
No rest wavelength, natural width, temperature coefficient, or density coefficient
is hardcoded from the dataset. Fit-based models reject inputs whose log-intensity
fit RMSE exceeds 0.02, including incompatible multi-peak profiles.

Selection uses approximately 800 development spectra and reserves 200 for final
testing. Three development folds screen all listed configurations; the best
candidate per model family and the top two overall are compared on five
development folds. Density and temperature choose their models independently,
using log10 target RMSE. The selected models are evaluated on the reserved data,
then refitted on all 1,000 spectra for deployment. Test results belong to the
development-only fit, not the final refit. Split indices, configurations, fold
scores, convergence warnings, and timings are saved.

Exactly identical spectra, including their wavelength coordinates, are kept
together across splits. Related simulations that are not duplicates need separate
grouping information. `--split archive` applies only when multiple independent
archives are available; it cannot evaluate this one-file dataset independently.

Results on these synthetic profiles measure interpolation within the supplied
simulation family. They do not validate performance on noisy measurements,
different atomic species/transitions, or parameter ranges outside training.
Wavelength shifts can be extremely small, and measured spectra may not preserve
the precision present here. The fit model's shape check does not establish that
an unfamiliar spectrum has the same environmental calibration.

## Run

```sh
cd "/Users/arnavjain/Downloads/GitHub/ml_lineshapes_fri26/dev/Arnav Jain"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python -m lineshape_ml audit --output data_audit.json

# Full model search (default).
.venv/bin/python -m lineshape_ml train --trees 300

# Restrict the comparison to random forests.
.venv/bin/python -m lineshape_ml train --model random_forest --output-dir artifacts/forest

# Restrict to fit-based candidates and the constant baseline.
.venv/bin/python -m lineshape_ml train --representations voigt_features \
  --output-dir artifacts/voigt
```

The local environment is already prepared. Python 3.12 or newer is supported.
Training outputs are:

| File in `artifacts/` | Purpose |
| --- | --- |
| `model.joblib` | Selected models refitted on all 1,000 spectra; use for new predictions |
| `evaluation_model.joblib` | Selected models fitted on development spectra; reproduces held-out predictions |
| `metrics.json` | Complete model comparison, test metrics, sample IDs, splits, and input hashes |
| `benchmark.csv` | Screening and final cross-validation scores in a portable table |
| `evaluation.png` | Held-out prediction plots and model-family comparisons |

The evaluation includes native-unit MAE/RMSE/R², log-space RMSE/R², median and
90th-percentile absolute percentage errors, the fraction within 10%, and median
multiplicative error. Read log metrics alongside native metrics because density
spans almost nine orders of magnitude.

## Predict

Inputs must contain linear intensity and the original wavelength coordinates.
Use a single `(bins, 2)` x/intensity `.npy`, `(2, bins)` `.npy`, or a named `.npz`
with `intensity` of shape `(samples, bins)` and `x` of shape `(bins,)` or
`(samples, bins)`. The archive's `lines` layout is also accepted. Keep the 500
intensity bins used by this saved model. Different per-spectrum grids are
supported when every row has matching, increasing coordinates.

```sh
.venv/bin/python -m lineshape_ml predict \
  --model artifacts/model.joblib --input /path/to/spectrum.npy

.venv/bin/python -m lineshape_ml predict \
  --model artifacts/model.joblib --input /path/to/batch.npz --samples 10 \
  --output artifacts/predictions.json

# Runnable example from the held-out set; compare with example_truth.json.
.venv/bin/python -m lineshape_ml predict \
  --model artifacts/evaluation_model.joblib --input artifacts/example_spectrum.npz
```

The saved pipeline performs its chosen feature extraction and intensity
transformation. Prediction does not use labels embedded in an input archive.
Load only trusted `.joblib` files, since deserialization can execute code.

## Other requested parameters

The updated files provide density and temperature labels only. Magnetic field,
redshift, element, charge state, and transition currently return `null` with
status `missing_training_labels`. Filename-derived guesses are not assigned.

To train these parameters, pass `--metadata /path/to/labels.csv`. For the updated
dataset this CSV must contain 1,000 rows, with `sample_index` containing each
integer 0 through 999 once, and any complete columns below:

| Columns | Treatment |
| --- | --- |
| `magnetic_field`, `redshift` | Separate continuous regressions |
| `element`, `charge_state` | Separate classifiers; charge states must be nonnegative integers |
| `n1`, `n2` | Joint classification of the transition pair; provide both columns |

A categorical label constant across all rows is reported as `constant_label`,
which describes an assumption of the dataset rather than learned discrimination.
Shuffled metadata rows are aligned by `sample_index`.

The supplied slide's indicator mapping remains the guide for physical features:

| Parameter | Suggested indicators |
| --- | --- |
| Density | Width, peak-center shift |
| Temperature | Width, relative peak heights |
| Magnetic field | Width, shift, peak count |
| Redshift | Peak-center shift |
| Element | Peak wavelengths, relative heights |
| Charge state | Peak wavelengths, peak count |
| Transition | Peak wavelengths, count, relative heights |

The slide does not specify units, reference wavelengths, quantitative width
definitions, or per-spectrum labels. The implemented generic features include
prominence-based widths, intensity-weighted moments computed with nonuniform
grid integration, peak counts, relative heights, and training-derived center
offsets. References fitted from training data are not physical rest wavelengths.

## Verification and references

```sh
.venv/bin/python -m unittest discover -s tests -v
```

20 tests passed, covering current/legacy alignment, use of all 1,000 new pairs,
label-shuffling rejection, native-grid widths and shifts, duplicate grouping,
linear/log/model comparisons, held-out splits, known Voigt parameter recovery,
amplitude invariance, saved-model inference, and rejection of incompatible
multi-peak inputs by the fit-based model.

Implementation references: [SciPy Voigt profile](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.voigt_profile.html),
[Gaussian processes](https://scikit-learn.org/stable/modules/gaussian_process.html),
[kernel ridge regression](https://scikit-learn.org/stable/modules/kernel_ridge.html),
[neural networks](https://scikit-learn.org/stable/modules/neural_networks_supervised.html),
and [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).
