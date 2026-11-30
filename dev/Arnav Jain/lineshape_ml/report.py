"""python -m lineshape_ml.report  -> figures in figures/ and results_table.md from artifacts/results_*.json"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import data, targets, noise, features
from .run import ART, GRID_P, GRID_W, key, setup, test_noisy, cells

FIG = os.path.join(data.HERE, 'figures'); os.makedirs(FIG, exist_ok=True)
MODELS = [('rf_single', 'Random forest (single)', '#0072B2'), ('rf_twostage_soft', 'Two-stage forest (classifier→specialists)', '#E69F00'),
          ('rf_universal', 'Random forest (one model, all noise levels)', '#009E73'), ('cnn_log', 'CNN, log y-axis', '#CC3311'),
          ('cnn_linear', 'CNN, linear y-axis', '#7F7F7F')]
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})


def load():
    r = json.load(open(f'{ART}/results_forest.json'))
    for k, v in json.load(open(f'{ART}/results_cnn.json')).items():
        r[k].update(v)
    return r


def wl(W):
    return 'none' if W is None else str(W)


def fig_vs_poisson(R):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, (m, t) in zip(ax, [('mae_ne_dex', 'density error (dex)'), ('mae_Te_dex', 'temperature error (dex)'), ('acc_stage', 'dominant charge-stage accuracy')]):
        for k, name, c in MODELS:
            a.plot(GRID_P, [R[key(P, None)][k][m] for P in GRID_P], 'o-', c=c, label=name, lw=2, ms=5)
        a.set_xscale('log'); a.set_xlabel('Poisson SNR  (photons = SNR²)'); a.set_title(t, loc='left')
        if m != 'acc_stage': a.set_yscale('log')
    ax[0].legend(fontsize=8, frameon=False); fig.suptitle('Poisson noise only (no white noise)', x=.01, ha='left', fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{FIG}/error_vs_snr.png', dpi=140); plt.close(fig)


def fig_heat(R, k, name):
    fig, ax = plt.subplots(2, 1 if False else 2, figsize=(10, 8))
    for row, (m, t) in enumerate([('mae_ne_dex', 'density'), ('mae_Te_dex', 'temperature')]):
        for col, kk in enumerate(['rf_single', k]):
            Z = np.array([[R[key(P, W)][kk][m] for W in GRID_W] for P in GRID_P])
            a = ax[row, col]; im = a.imshow(Z, cmap='viridis_r', norm=matplotlib.colors.LogNorm(.003, .5), origin='lower')
            a.set_xticks(range(len(GRID_W))); a.set_xticklabels([wl(W) for W in GRID_W]); a.set_yticks(range(len(GRID_P))); a.set_yticklabels(GRID_P)
            a.set_xlabel('White-noise SNR'); a.set_ylabel('Poisson SNR'); a.grid(False)
            a.set_title(f'{t} error (dex): {dict((a_, b_) for a_, b_, _ in MODELS)[kk]}', fontsize=9, loc='left')
            for i in range(Z.shape[0]):
                for j in range(Z.shape[1]):
                    a.text(j, i, f'{Z[i, j]:.3f}', ha='center', va='center', fontsize=8, color='w' if Z[i, j] < .05 else 'k')
    fig.tight_layout(); fig.savefig(f'{FIG}/{name}', dpi=140); plt.close(fig)


def fig_spectra():
    d, Y, dom, tr, te, n_ka = setup(); i = [j for j in te if dom[j] == 1][0]
    fig, ax = plt.subplots(2, 3, figsize=(14, 6), sharex='col')
    for col, (P, W) in enumerate([(1000, None), (100, None), (25, 25)]):
        nz, N = noise.make_noisy(d['clean'][[i]], d['counts'][[i]], P, W, seed=3)
        x = np.arange(nz.shape[1])
        for row, sc in enumerate(['linear', 'log']):
            f = features.featurize(nz, n_ka, N, 4, sc)[0]; a = ax[row, col]
            a.plot(f, lw=.8, c='#0072B2'); a.set_title(f'SNR_P={P}, SNR_W={wl(W)}  |  {sc} y-axis' if row == 0 else f'{sc} y-axis', fontsize=9, loc='left')
            a.axvline(n_ka // 4, c='k', lw=.5, ls=':')
    ax[1, 1].set_xlabel('rebinned bin (left of dotted line = Ka window, right = Kb window)')
    fig.suptitle(f'Same spectrum (ne={d["ne"][i]:.1e} cm⁻³, Te={d["te"][i]:.0f} eV) at three noise levels', x=.01, ha='left', fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{FIG}/example_spectra.png', dpi=140); plt.close(fig)


def fig_scatter():
    import torch
    from . import cnn
    d, Y, dom, tr, te, n_ka = setup()
    ck = torch.load(f'{ART}/cnn_log.pt', weights_only=False)
    net = cnn.Net(cnn.prep(d['clean'][:2], n_ka, np.array([1e4, 1e4]), 'log')[0].shape[1]).to(cnn.DEV); net.load_state_dict(ck['state']); net.eval()
    net.mu, net.sd, net.scale, net.n_ka = ck['mu'], ck['sd'], 'log', n_ka
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for col, (P, W) in enumerate([(100, None), (25, None), (25, 25)]):
        cid = [c for c in cells() if c[1] == P and c[2] == W][0][0]
        nz, N = test_noisy(d, te, cid, P, W); p, _ = cnn.predict(net, nz, np.full(len(te), N))
        for row, (j, lab, lim) in enumerate([(0, 'log10 density [cm⁻³]', (20, 23)), (1, 'log10 temperature [eV]', (1.4, 3))]):
            a = ax[row, col]; a.scatter(Y[te, j], p[:, j], s=3, alpha=.4, c='#CC3311'); a.plot(lim, lim, 'k', lw=1)
            a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel('true'); a.set_ylabel('predicted'); a.grid(False)
            a.set_title(f'{lab}\nSNR_P={P}, SNR_W={wl(W)}  (MAE {np.abs(p[:, j] - Y[te, j]).mean():.3f} dex)', fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(f'{FIG}/predicted_vs_true.png', dpi=140); plt.close(fig)


def tables(R):
    out = ['| Poisson SNR | White SNR | ' + ' | '.join(n.split(' (')[0] + (' (' + n.split(' (')[1] if '(' in n else '') for _, n, _ in MODELS) + ' |', '|' + '---|' * (2 + len(MODELS))]
    for P in GRID_P:
        for W in GRID_W:
            r = R[key(P, W)]
            out.append(f'| {P} | {wl(W)} | ' + ' | '.join(f'{r[k]["mae_ne_dex"]:.3f} / {r[k]["mae_Te_dex"]:.3f}' for k, _, _ in MODELS) + ' |')
    open(f'{data.HERE}/results_table.md', 'w').write('Density error / temperature error, both in dex (mean absolute error on 2,000 held-out spectra)\n\n' + '\n'.join(out) + '\n')


if __name__ == '__main__':
    R = load(); fig_vs_poisson(R); fig_heat(R, 'cnn_linear', 'heatmap_error.png'); fig_spectra(); fig_scatter(); tables(R)
