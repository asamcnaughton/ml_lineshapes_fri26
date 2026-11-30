"""Estimate (ne, Te, dominant charge stage, stage shares) for noisy spectra produced by add_noise.py.
   python -m lineshape_ml predict artifacts/noisy/batch13_Ox_K/snrP100_snrW100_s0 [--n 5]"""
import os, sys, argparse
import numpy as np, torch
from . import cnn, data
from .data import ION


def load_model(scale='linear'):
    ck = torch.load(os.path.join(data.HERE, 'artifacts', f'cnn_{scale}.pt'), weights_only=False)
    L = cnn.prep(np.zeros((2, 2621), np.float32) + 1, ck['n_ka'], np.array([1e4, 1e4]), scale)[0].shape[1]
    net = cnn.Net(L).to(cnn.DEV); net.load_state_dict(ck['state']); net.eval()
    net.mu, net.sd, net.scale, net.n_ka = ck['mu'], ck['sd'], scale, ck['n_ka']
    return net


def estimate(net, noisy_ka_kb, N):
    """noisy_ka_kb: (n, 2621) photon counts (Ka bins then Kb bins). N: total photons (= snr_poisson**2). Returns dict of arrays."""
    p, c = cnn.predict(net, np.asarray(noisy_ka_kb, np.float32), np.full(len(noisy_ka_kb), float(N)))
    sh = np.clip(p[:, 2:], 0, None); sh /= sh.sum(1, keepdims=True)
    return {'ne_cm3': 10 ** p[:, 0], 'Te_eV': 10 ** p[:, 1], 'stage': np.array(ION)[c], 'stage_share': sh}


def main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument('folder'); ap.add_argument('--n', type=int, default=5); a = ap.parse_args(argv)
    ka, kb = np.load(os.path.join(a.folder, 'Ka.npz')), np.load(os.path.join(a.folder, 'Kb.npz'))
    X = np.concatenate([ka['noisy'][:, 0], kb['noisy'][:, 0]], 1).astype(np.float32)   # first noise draw
    r = estimate(load_model(), X, float(ka['N']))
    print('spec  ne_true ne_pred   Te_true Te_pred  stage')
    for i in range(min(a.n, len(X))):
        print(f'{int(ka["index"][i]):4d} {ka["ne"][i]:9.2e} {r["ne_cm3"][i]:9.2e} {ka["te"][i]:7.1f} {r["Te_eV"][i]:7.1f}  {r["stage"][i]}')
