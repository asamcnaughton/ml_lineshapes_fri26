"""Turn a (noisy) spectrum into model features: rebin -> normalise -> choose y-axis scale (linear / sqrt / log)."""
import numpy as np


def rebin(x, n_ka, factor):
    """Sum `factor` adjacent bins, separately inside the Ka and Kb windows (so windows never mix)."""
    out = []
    for seg in (x[:, :n_ka], x[:, n_ka:]):
        m = seg.shape[1] // factor * factor
        out.append(seg[:, :m].reshape(len(seg), -1, factor).sum(2))
    return np.concatenate(out, axis=1)


def featurize(noisy, n_ka, N, rebin_factor=4, scale='log'):
    """noisy: photon counts per bin. N: total photons in the spectrum (known: snr_poisson**2).
    scale: 'linear' = fraction of photons per bin; 'sqrt' = sqrt of that (Poisson variance-stabilising);
           'log'    = log10(fraction + 0.5/N)  (the 0.5/N floor ~ half a photon, so empty bins sit at a flat floor)."""
    N = np.asarray(N, dtype=np.float64)
    Nc = np.maximum(N, 1.0)
    Nc = Nc[:, None] if Nc.ndim else Nc            # N may be one number or one per spectrum
    x = rebin(noisy, n_ka, rebin_factor) / Nc
    if scale == 'linear':
        return x
    if scale == 'sqrt':
        return np.sqrt(np.clip(x, 0, None))
    if scale == 'log':
        return np.log10(np.clip(x, 0, None) + 0.5 / Nc)
    raise ValueError(scale)
