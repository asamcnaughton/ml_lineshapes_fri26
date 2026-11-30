"""What we ask the models to predict. Only ne and Te are free parameters in this dataset (see README)."""
import numpy as np
from .data import ION

NAMES = ['log10_ne', 'log10_Te', 'share_H', 'share_He', 'share_Li']


def make_targets(d):
    """Y: (n,5) = log10 ne [cm^-3], log10 Te [eV], photon share of H-/He-/Li-like stage (sums to 1).
    dom: dominant charge stage per spectrum (0=H-like, 1=He-like, 2=Li-like) -> the stage-1 classifier label."""
    share = d['share'] / d['share'].sum(1, keepdims=True)
    Y = np.c_[np.log10(d['ne']), np.log10(d['te']), share]
    return Y.astype(np.float32), share.argmax(1)


def split(d, dom, seed=0, test_size=0.2):
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(dom)), test_size=test_size, random_state=seed, stratify=dom)


def metrics(Y, P, dom=None, dom_pred=None):
    """MAE in dex for log ne / log Te (0.1 dex = 26 % error), MAE of the photon shares, classifier accuracy."""
    m = {'mae_ne_dex': float(np.abs(P[:, 0] - Y[:, 0]).mean()),
         'mae_Te_dex': float(np.abs(P[:, 1] - Y[:, 1]).mean()),
         'mae_share': float(np.abs(P[:, 2:] - Y[:, 2:]).mean()),
         'r2_ne': float(1 - ((P[:, 0] - Y[:, 0]) ** 2).sum() / ((Y[:, 0] - Y[:, 0].mean()) ** 2).sum()),
         'r2_Te': float(1 - ((P[:, 1] - Y[:, 1]) ** 2).sum() / ((Y[:, 1] - Y[:, 1].mean()) ** 2).sum())}
    if dom is not None and dom_pred is not None:
        m['acc_stage'] = float((dom == dom_pred).mean())
    return m
