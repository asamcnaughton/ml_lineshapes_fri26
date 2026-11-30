"""Round 2: better CNNs (longer / wider / ensembled) and CNN+forest blends, with blend weights chosen on a VALIDATION set.
   python -m lineshape_ml.improve cnn <v1|v2|v4>   (train one CNN, save its val+test predictions for every noise cell)
   python -m lineshape_ml.improve rf                  (matched single forest, same cells)
   python -m lineshape_ml.improve blend               (ensemble + blends + table)"""
import sys, os, json, time
import numpy as np
from sklearn.model_selection import train_test_split
from . import data, targets, noise, features, forest
from .run import ART, GRID_P, GRID_W, RB, cells, key, setup

VARIANTS = {'v1': dict(epochs=60, width=1, seed=0),      # the original CNN (re-trained on 7,000 spectra for a fair comparison)
            'v2': dict(epochs=150, width=1, seed=0),
            'v4': dict(epochs=150, width=1, seed=1)}
PRED = os.path.join(ART, 'preds'); os.makedirs(PRED, exist_ok=True)


def split3():
    d, Y, dom, tr, te, n_ka = setup()
    fit, val = train_test_split(tr, test_size=1000, random_state=1, stratify=dom[tr])
    return d, Y, dom, fit, val, te, n_ka


def noisy_for(d, idx, cid, P, W, which):            # which: 'val' or 'test' -> fixed, distinct noise draws
    return noise.make_noisy(d['clean'][idx], d['counts'][idx], P, W, seed=(5000 if which == 'val' else 1000) + cid)


def run_cnn(name):
    from . import cnn
    import torch
    d, Y, dom, fit, val, te, n_ka = split3(); cfg = VARIANTS[name]; t0 = time.time()
    net = cnn.train(d['clean'][fit], d['counts'][fit], Y[fit], dom[fit], n_ka, 'linear', cfg['epochs'], seed=cfg['seed'], width=cfg['width'],
                    log=lambda s: print(f'[{name}] {s}', flush=True))
    print(f'[{name}] trained in {time.time() - t0:.0f}s', flush=True)
    torch.save({'state': net.state_dict(), 'mu': net.mu, 'sd': net.sd, 'scale': 'linear', 'n_ka': n_ka, 'width': cfg['width']}, os.path.join(ART, f'cnn2_{name}.pt'))
    out = {}
    for cid, P, W in cells():
        for which, idx in (('val', val), ('test', te)):
            nz, N = noisy_for(d, idx, cid, P, W, which)
            out[f'{key(P, W)}|{which}'] = cnn.predict(net, nz, np.full(len(idx), N))[0]
    np.savez_compressed(os.path.join(PRED, f'{name}.npz'), **out)


def run_rf():
    d, Y, dom, fit, val, te, n_ka = split3(); out = {}; t0 = time.time()
    for cid, P, W in cells():
        ntr, N = noise.make_noisy(d['clean'][fit], d['counts'][fit], P, W, seed=cid)
        m = forest.SingleForest().fit(features.featurize(ntr, n_ka, N, RB, 'linear'), Y[fit])
        for which, idx in (('val', val), ('test', te)):
            nz, _ = noisy_for(d, idx, cid, P, W, which)
            out[f'{key(P, W)}|{which}'] = m.predict(features.featurize(nz, n_ka, N, RB, 'linear'))[0]
        print(f'{time.time() - t0:.0f}s {key(P, W)}', flush=True)
    np.savez_compressed(os.path.join(PRED, 'rf.npz'), **out)


def blend():
    d, Y, dom, fit, val, te, n_ka = split3()
    L = {n: np.load(os.path.join(PRED, f'{n}.npz')) for n in ['rf', 'v1', 'v2', 'v4']}
    names = {'rf': 'Random forest (matched)', 'v1': 'CNN v1 (original, 60 ep)', 'v2': 'CNN v2 (150 ep)', 'v4': 'CNN v4 (150 ep, seed 2)',
             'ens': 'CNN ensemble (2 seeds, 150 ep)', 'blend': 'Ensemble + forest blend'}
    res, wts = {}, {}
    for cid, P, W in cells():
        k = key(P, W); P_ = {n: {w: L[n][f'{k}|{w}'] for w in ('val', 'test')} for n in L}
        for w in ('val', 'test'):
            P_.setdefault('ens', {})[w] = np.mean([P_[n][w] for n in ('v2', 'v4')], 0)
        bl, wk = {}, []
        for j in range(P_['rf']['val'].shape[1]):
            errs = [(np.abs(a * P_['rf']['val'][:, j] + (1 - a) * P_['ens']['val'][:, j] - Y[val, j]).mean(), a) for a in np.linspace(0, 1, 11)]
            wk.append(min(errs)[1])
        a = np.array(wk)
        P_['blend'] = {w: a * P_['rf'][w] + (1 - a) * P_['ens'][w] for w in ('val', 'test')}
        res[k] = {n: targets.metrics(Y[te], P_[n]['test'], dom[te], P_[n]['test'][:, 2:].argmax(1)) for n in names}
        wts[k] = {'forest_weight_ne': float(a[0]), 'forest_weight_Te': float(a[1])}
    json.dump({'results': res, 'weights': wts}, open(os.path.join(ART, 'results_round2.json'), 'w'), indent=1)
    show = ['rf', 'v1', 'v2', 'ens', 'blend']
    lines = ['Density error / temperature error (dex), mean absolute error on the same 2,000 held-out spectra; all models trained on 7,000 spectra\n',
             '| Poisson SNR | White SNR | ' + ' | '.join(names[n] for n in show) + ' |', '|' + '---|' * (2 + len(show))]
    for P in GRID_P:
        for W in GRID_W:
            r = res[key(P, W)]
            lines.append(f'| {P} | {"none" if W is None else W} | ' + ' | '.join(f'{r[n]["mae_ne_dex"]:.3f} / {r[n]["mae_Te_dex"]:.3f}' for n in show) + ' |')
    open(os.path.join(data.HERE, 'results_round2.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    avg = {n: np.mean([[res[k][n]['mae_ne_dex'], res[k][n]['mae_Te_dex']] for k in res], 0) for n in names}
    print({n: [round(x, 4) for x in v] for n, v in avg.items()})


if __name__ == '__main__':
    {'cnn': lambda: run_cnn(sys.argv[2]), 'rf': run_rf, 'blend': blend}[sys.argv[1]]()
