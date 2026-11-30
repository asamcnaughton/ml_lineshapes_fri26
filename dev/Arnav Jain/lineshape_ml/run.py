"""Experiment runner.   python -m lineshape_ml.run forest | cnn | report
Every model is scored on the SAME noisy copy of the SAME 2,000 held-out spectra for each (SNR_poisson, SNR_white) cell."""
import sys, os, json, time, itertools
import numpy as np
from . import data, targets, noise, features, forest

ART = os.path.join(data.HERE, 'artifacts')
GRID_P = [10, 25, 100, 300, 1000]            # total photons N = P^2  (100 ... 1,000,000)
GRID_W = [None, 300, 100, 25, 10]            # None = no white noise; smaller = more white noise
RB = 4                                       # rebin factor for the forest features


def cells():
    return [(i * len(GRID_W) + j, P, W) for i, P in enumerate(GRID_P) for j, W in enumerate(GRID_W)]


def key(P, W):
    return f'P{P}_W{"none" if W is None else W}'


def setup():
    d = data.load(); Y, dom = targets.make_targets(d); tr, te = targets.split(d, dom)
    return d, Y, dom, tr, te, int(d['n_ka'])


def test_noisy(d, te, cid, P, W):
    return noise.make_noisy(d['clean'][te], d['counts'][te], P, W, seed=1000 + cid)


def run_forest():
    d, Y, dom, tr, te, n_ka = setup(); res = {}; t0 = time.time()
    # --- matched models: retrained at every noise level
    for cid, P, W in cells():
        ntr, N = noise.make_noisy(d['clean'][tr], d['counts'][tr], P, W, seed=cid)
        nte, _ = test_noisy(d, te, cid, P, W)
        Xtr, Xte = (features.featurize(a, n_ka, N, RB, 'linear') for a in (ntr, nte))
        r = {}
        s = forest.SingleForest().fit(Xtr, Y[tr]); p, c = s.predict(Xte)
        r['rf_single'] = targets.metrics(Y[te], p, dom[te], c)
        t = forest.TwoStageForest().fit(Xtr, Y[tr], dom[tr])
        for mode in ('soft', 'hard', 'oracle'):
            p, c = t.predict(Xte, mode, dom[te]); r[f'rf_twostage_{mode}'] = targets.metrics(Y[te], p, dom[te], c)
        res[key(P, W)] = r
        print(f'{time.time() - t0:5.0f}s {key(P, W):14s} single ne/Te {r["rf_single"]["mae_ne_dex"]:.3f}/{r["rf_single"]["mae_Te_dex"]:.3f} | '
              f'2-stage soft {r["rf_twostage_soft"]["mae_ne_dex"]:.3f}/{r["rf_twostage_soft"]["mae_Te_dex"]:.3f} acc {r["rf_twostage_soft"]["acc_stage"]:.3f} | '
              f'oracle {r["rf_twostage_oracle"]["mae_ne_dex"]:.3f}/{r["rf_twostage_oracle"]["mae_Te_dex"]:.3f}', flush=True)
    # --- universal forest: ONE model trained on a mixture of noise levels (sees log N as an extra feature)
    rng = np.random.default_rng(7); Xs, Ys = [], []
    for _ in range(4):
        P, W = noise.sample_noise_levels(len(tr), rng)
        nz, N = noise.make_noisy_mixed(d['clean'][tr], d['counts'][tr], P, W, rng)
        Xs.append(np.c_[features.featurize(nz, n_ka, N, RB, 'linear'), np.log10(N)]); Ys.append(Y[tr])
    u = forest.SingleForest(100).fit(np.concatenate(Xs), np.concatenate(Ys)); print('universal forest trained', flush=True)
    for cid, P, W in cells():
        nte, N = test_noisy(d, te, cid, P, W)
        X = np.c_[features.featurize(nte, n_ka, N, RB, 'linear'), np.full(len(te), np.log10(N))]
        p, c = u.predict(X); res[key(P, W)]['rf_universal'] = targets.metrics(Y[te], p, dom[te], c)
    json.dump(res, open(os.path.join(ART, 'results_forest.json'), 'w'), indent=1)


def run_cnn(epochs=60):
    from . import cnn
    import torch
    d, Y, dom, tr, te, n_ka = setup(); res = {}
    for scale in ('log', 'linear'):
        t0 = time.time()
        net = cnn.train(d['clean'][tr], d['counts'][tr], Y[tr], dom[tr], n_ka, scale, epochs, log=lambda s: print(s, flush=True))
        print(f'cnn-{scale} trained in {time.time() - t0:.0f}s', flush=True)
        torch.save({'state': net.state_dict(), 'mu': net.mu, 'sd': net.sd, 'scale': scale, 'n_ka': n_ka}, os.path.join(ART, f'cnn_{scale}.pt'))
        for cid, P, W in cells():
            nte, N = test_noisy(d, te, cid, P, W)
            p, c = cnn.predict(net, nte, np.full(len(te), N))
            res.setdefault(key(P, W), {})[f'cnn_{scale}'] = targets.metrics(Y[te], p, dom[te], c)
    json.dump(res, open(os.path.join(ART, 'results_cnn.json'), 'w'), indent=1)


if __name__ == '__main__':
    {'forest': run_forest, 'cnn': run_cnn}[sys.argv[1]]()
