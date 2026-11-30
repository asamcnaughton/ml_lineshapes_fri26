"""Noise injection. Uses add_noise() from the course script add_noise.py (copied next to this package) so the
noise model is exactly the one defined there:  Poisson(clean rescaled to N = snr_poisson^2 photons) + N(0, sigma),
sigma per bin = N / (snr_white * sqrt(Nbins)).   snr_white = None/inf -> no white noise."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from add_noise import add_noise          # noqa: E402


def make_noisy(clean, counts, snr_poisson, snr_white=None, seed=0):
    """clean: (n, nbins) photons-per-bin at `counts` photons. Returns noisy photon counts (float32), shape (n, nbins)."""
    rng = np.random.default_rng(seed)
    N = float(snr_poisson) ** 2
    nbins = clean.shape[1]
    sigma = 0.0 if snr_white in (None, np.inf) else N / (snr_white * np.sqrt(nbins))
    noisy = add_noise(clean.astype(np.float64), counts[:, None], N, sigma, rng)
    return noisy.astype(np.float32), N


def sample_noise_levels(n, rng, p_range=(8, 1200), w_range=(8, 1000), p_white_none=0.3):
    """Random per-spectrum noise levels (log-uniform SNRs) for training noise-robust 'universal' models."""
    P = np.exp(rng.uniform(np.log(p_range[0]), np.log(p_range[1]), n))
    W = np.exp(rng.uniform(np.log(w_range[0]), np.log(w_range[1]), n))
    W[rng.random(n) < p_white_none] = np.inf
    return P, W


def make_noisy_mixed(clean, counts, P, W, rng, n_bins=None):
    """Like make_noisy but every spectrum has its own (snr_poisson, snr_white) -> returns noisy (float32) and N per spectrum."""
    N = P ** 2
    nb = clean.shape[1]
    sigma = np.where(np.isinf(W), 0.0, N / (W * np.sqrt(nb)))
    noisy = add_noise(clean.astype(np.float64), counts[:, None], N[:, None], sigma[:, None], rng)
    return noisy.astype(np.float32), N
