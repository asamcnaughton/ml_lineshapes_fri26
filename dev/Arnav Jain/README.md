# Reading plasma conditions from noisy X-ray lineshapes

Given one noisy oxygen K-shell spectrum (Ka + Kb windows, 2,621 bins), the code returns a best guess for
**electron density, electron temperature, and the dominant charge stage**.

## The short answer

| Question | Answer |
|---|---|
| Which model is best? | **A blend of CNN + random forest** (round 2, below). On its own, the CNN wins when data are noisy (SNR ≲ 100) and the forest wins when they are clean. |
| Is the classifier → specialists idea worth it? | **Implemented and tested: it works, but it does not beat one plain random forest.** Even handing the specialists the *true* charge stage gave no gain (see below). |
| Does a log y-axis help? | **Not for random forests (provably identical), and not for the CNN either:** linear was equal or better. |
| How accurate is it? | Density within **~13 %** and temperature within **~9–10 %** at only ~600 photons (SNR 25). Within **~5 % / ~3 %** at SNR 100. |

Errors below are in **dex** (powers of ten): 0.01 dex ≈ 2.3 %, 0.05 dex ≈ 12 %, 0.1 dex ≈ 26 %. The parameters span
3 dex in density (1e20–1e23 cm⁻³) and 1.6 dex in temperature (25–1000 eV), so "always guess the middle" scores 0.75 / 0.40 dex.

## ⚠️ What is (and isn't) in this dataset

You asked for Density, Temperature, Magnetic field, Redshift, Element, Charge state and Transition. **Only two of
these are actually varied and labelled in the data:**

| Parameter | In the data? | What I did |
|---|---|---|
| Density (ne), Temperature (Te) | ✅ the CSV in each zip | Predicted directly |
| Charge state | ⚠️ not a label, but each spectrum stores the light from H-like, He-like and Li-like oxygen separately | Derived the **dominant stage** (classifier label) and the **photon share of each stage** |
| Element | ❌ always oxygen (`Ox_K`, 550 eV window) | Nothing to learn |
| Magnetic field, redshift | ❌ not present in any file | Not possible with this data |
| Transition (n1, n2) | ❌ no per-line labels | Not possible with this data |

If B / redshift / per-line labels exist in another version of the data, the pipeline extends naturally. Add them to
`targets.py` and the networks and forests pick them up.

## Results

All numbers are **mean absolute error on 2,000 held-out spectra** that no model saw in training
(split by spectrum, so there is no leakage; a shuffled-label control scores at the "guess the middle" baseline).
Full 25-cell table: [`results_table.md`](results_table.md).

![error vs SNR](figures/error_vs_snr.png)

Density error (dex), Poisson noise only, plus the effect of adding white noise:

| Poisson SNR (photons) | RF single | RF two-stage | RF one-for-all | **CNN (linear)** |
|---|---|---|---|---|
| 10 (100) | 0.160 | 0.162 | 0.169 | **0.113** |
| 25 (625) | 0.069 | 0.071 | 0.071 | **0.053** |
| 100 (10⁴) | 0.022 | 0.022 | 0.022 | **0.020** |
| 300 (9·10⁴) | **0.011** | 0.011 | 0.013 | 0.013 |
| 1000 (10⁶) | **0.008** | 0.009 | 0.011 | 0.012 |

Temperature errors follow the same pattern and are about half as large (e.g. 0.036 dex for the CNN at SNR 25, 0.004 for the matched RF at SNR 1000).
Charge-stage accuracy is **98.5–99.9 %** for every model and noise level.

**Both noise types, side by side** (density error in dex, SNR_Poisson = 100 / 1000):

![heatmap](figures/heatmap_error.png)

- **Poisson noise is the main limit.** Error falls roughly as 1/SNR until the model-specific floor.
- **White noise matters more as photons get plentiful**, because it becomes the dominant error. At Poisson SNR 25 even SNR_white = 25 costs only ~30 % extra error.
  At Poisson SNR 1000 the forest's density error goes 0.008 → 0.017 (SNR_white 100) → 0.059 (SNR_white 10). The CNN is more tolerant (0.012 → 0.015 → 0.066).
- **White noise alone** is the SNR_Poisson = 1000 row (10⁶ photons, so Poisson is negligible). Poisson alone is the "none" column.
- The CNN handles all noise levels with **one** model. The "RF one-for-all" was also trained on mixed noise and gives up a little accuracy at high SNR compared with a forest retrained for each level.

Predicted vs. true (CNN, three noise levels):

![scatter](figures/predicted_vs_true.png)

What the data look like at those noise levels (linear and log y-axis):

![spectra](figures/example_spectra.png)

## Which model, and why

1. **Single random forest** (matched: retrained at each noise level). Best when photons are plentiful (SNR ≥ 300). Fast, no tuning.
2. **Two-stage random forest** (your idea): a classifier picks the dominant charge stage, then a specialist forest for that stage predicts ne and Te.
   Tested three ways: soft-blended, hard routing, and *oracle* routing with the true stage.
   All three match the single forest within ±0.003 dex. The classifier is ~99 % accurate, and even a perfect classifier does not help,
   because one forest already learns the stage from the spectrum itself. The specialists also see 1.6–11× fewer training spectra each
   (only 873 of 10,000 spectra are Li-like). It is kept in the code (`forest.TwoStageForest`) and is a fair result to report.
3. **1D CNN, trained on fresh random noise every epoch.** Each epoch the clean training spectra are re-noised, so the network effectively sees
   thousands of noise draws per spectrum. This is why it wins at low SNR, where forests overfit the particular noise they were given.
   One model covers all noise levels (it is told the photon count N). The trade-off is a higher floor at very high SNR (0.012 vs 0.008 dex),
   which round 2 showed is **not** simply under-training (see below).

**Recommendation:** use the CNN + forest blend (round 2). If you need one simple model: the CNN for noisy data, a forest for clean data.
If you want to extend the two-stage idea, specialise on something the single model finds hard (e.g. the low-SNR regime), not on charge stage.

### Log vs. linear y-axis
Random forests split on feature *rank*, so a log transform of intensity changes nothing (confirmed: identical errors to 3 decimals in a pre-test).
For the CNN I trained both versions: **linear was equal at low SNR and clearly better at high SNR** (0.012 vs 0.034 dex at SNR 1000).
The log version has to treat "empty bin" as a noise-dependent floor, which costs it precision. This is one training run per variant, so treat the
high-SNR gap as likely rather than certain.

## Round 2: can we do better? (longer-trained CNNs, ensembling, blending)

Two ideas tested. To keep it honest, 1,000 of the 8,000 training spectra were held out as a **validation set**, where blend weights were chosen.
The **test set was never used for choosing anything**. Every model below was trained on the remaining 7,000 spectra,
including a re-trained copy of the original CNN, so the comparison is like for like.

Average error over all 25 noise settings (density / temperature, dex; lower is better). Full table: [`results_round2.md`](results_round2.md).

| Model | Density | Temperature |
|---|---|---|
| Random forest (retrained per noise level) | 0.0736 | 0.0410 |
| CNN v1: original, 60 epochs | 0.0541 | 0.0343 |
| CNN v2: 150 epochs | 0.0524 | 0.0334 |
| CNN ensemble: two 150-epoch seeds | 0.0529 | 0.0328 |
| **Ensemble + forest blend** | **0.0502** | **0.0314** |

What this shows:
- **Training the CNN 2.5× longer helped only slightly** (~3 % better). The earlier idea that the CNN's high-SNR gap was just under-training was wrong: at SNR 1000 the gap to the forest stayed (0.013 vs 0.009 dex).
- **Averaging two CNN seeds did not help at high SNR** (0.016 there, no better than one model). Its errors there are systematic (the same in both networks), not random, so averaging can't remove them.
  The likely cause is the CNN's input or training setup, not too little training. I have not tracked down which.
- **Blending works.** The blend is best on average, ~7–8 % better than the CNN alone and ~30 % better than the forest alone.
  It takes the forest's accuracy at high SNR (e.g. 0.008 / 0.004 dex at SNR 1000, no white noise) and the CNN's at low SNR. For density, the blend is at least as good as the better of the two in all 25 cells (in some it simply picks one model).
  Benefits are smaller at low SNR, where it matches the CNN (e.g. 0.107 vs 0.107 dex at SNR 10).
- **Caveats:** one run per model, test set of 2,000 spectra, and differences of ~0.001–0.002 dex between the top models are within what I'd expect from noise.
  The blend needs a forest trained for the matching noise level, so it is not (yet) wired into `predict`, which uses the single CNN from round 1.
  Code: `lineshape_ml/improve.py` (`python -m lineshape_ml.improve cnn v2 | rf | blend`).

## How to run

```bash
cd "dev/Arnav Jain"
python -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt   # once

# 1) (optional) write noisy spectra to disk with the course script, configured in noise_inputs.txt
.venv/bin/python add_noise.py

# 2) reproduce all results (~25 min on a laptop; writes artifacts/results_*.json)
.venv/bin/python -m lineshape_ml forest
.venv/bin/python -m lineshape_ml cnn
.venv/bin/python -m lineshape_ml report        # figures/ + results_table.md

# 3) analyse spectra from add_noise.py output with the trained CNN
.venv/bin/python -m lineshape_ml predict artifacts/noisy/batch13_Ox_K/snrP100_snrW100_s0 --n 6
```

Note: `predict` on `batch13` is an in-sample demo (those spectra were in training). For an honest check use `report`, which only scores held-out spectra.

## Files

| File | Purpose |
|---|---|
| `add_noise.py`, `noise_inputs.txt` | Course noise script, paths changed to this repo (reads the zips directly). Currently set to batch13, SNR 25/100 to keep output small; use `files: all` for everything |
| `lineshape_ml/data.py` | Reads the 10 zips → one cached array file |
| `lineshape_ml/noise.py` | Calls `add_noise()` from the script (same noise model), plus random-noise-level sampling for training |
| `lineshape_ml/features.py` | Rebin → normalise → linear / sqrt / log y-axis |
| `lineshape_ml/forest.py` | Single and two-stage random forests |
| `lineshape_ml/cnn.py` | Multi-task 1D CNN |
| `lineshape_ml/run.py`, `report.py`, `predict.py` | Experiments, figures, inference |

## Details and limitations

- **Noise model**: exactly `add_noise.py`: Poisson at N = SNR_P² photons, then white noise with σ/bin = N / (SNR_W · √2621). White noise "alone" uses N = 10⁶.
- **Features**: bins summed within each window by 4 (forests) or 2 (CNN), divided by N.
- **Split**: 8,000 train / 2,000 test, stratified by dominant stage. Each noise level uses one noise draw of the test set.
- **Stage label / shares**: derived from the per-ion components stored in each file (photons inside the two windows). They are not given as labels by the data.
- **Not tested**: parameters outside the training ranges, real instrument data, different noise models, multiple random seeds. The CNN was only lightly tuned (see round 2).
