#!/usr/bin/env python3
"""
Poisson + white noise on the smooth (instrument-broadened, binned) spectra of ox_noisy_spectra.py batches.
add_noise(clean, counts_file, counts, bg, rng): clean (photons per bin for counts_file photons in all lines, including
any outside the windows) is rescaled to counts photons, then Poisson(clean) + Gaussian(0, bg) per bin.

Run settings are read from noise_inputs.txt (next to this script, or the file given as the only argument):
  path:  folder holding the batches (batchN_Ox_K folders and/or batchN_Ox_K.zip, read without unzipping)
  files: all, or a comma list of batch folders / zips in path
  snr_poisson: total-photon SNR; the spectrum (all lines) is scaled to N = snr_poisson^2 photons, then Poisson noise
  snr_white:   white-noise SNR, added after the Poisson step; sigma per bin = N / (snr_white * sqrt(Nbins)), Nbins the
               Ka + Kb bins, so the white noise summed in quadrature over both windows is N / snr_white (none: no white noise)
  draws, seed, out (optional; out defaults to path/noisy)
Every (snr_poisson, snr_white) pair is run. Output per batch and pair, in a new folder (never overwritten; _v2, _v3, ...
appended if it exists): out/batchN_Ox_K/snrP<p>_snrW<w>_s<seed>/{Ka,Kb}.npz + a copy of the inputs file.
  noisy (n_spec, draws, n_bins; float16 when |noisy| < 6e4), clean (n_spec, n_bins; float32, at N photons), index, ne, te,
  N, sigma, nbins, snr_poisson, snr_white, E0, dlnE, segments, seed, gen_seed, source
Draw j of spectrum k in window w is seeded by (seed, batch generation seed, k, j, w), so any realization can be regenerated alone.
"""
import os, sys, io, re, glob, shutil, zipfile
import numpy as np

def add_noise(clean, counts_file, counts, bg, rng):
    """ noisy photons per bin: Poisson of clean rescaled to counts photons, plus white noise of sigma bg """
    lam = clean*(counts/counts_file)
    return rng.poisson(lam) + rng.normal(0, bg, lam.shape)

def read_inputs(fn):
    """ key: value lines, # comments """
    inp = {}
    for line in open(fn):
        line = line.split('#')[0].strip()
        if ':' in line:
            k, v = line.split(':', 1); inp[k.strip().lower()] = v.strip()
    return inp

def snr_list(s):
    return [np.inf if v.lower() in ('none', 'inf') else float(v) for v in re.split(r'[,\s]+', s) if v]

def batches(path, files):
    """ batch name -> source (folder preferred over zip of the same batch) """
    if files.lower() == 'all':
        names = [os.path.basename(p) for p in glob.glob(os.path.join(path, 'batch*_Ox_K')) + glob.glob(os.path.join(path, 'batch*_Ox_K.zip'))]
    else:
        names = [f for f in re.split(r'[,\s]+', files) if f]
    src = {}
    for n in names:
        b = n[:-4] if n.endswith('.zip') else n
        d, z = os.path.join(path, b), os.path.join(path, b + '.zip')
        if b not in src:
            src[b] = d if os.path.isdir(d) else z if os.path.isfile(z) else sys.exit(f'{n}: not found in {path}')
    return dict(sorted(src.items(), key=lambda kv: int(re.findall(r'\d+', kv[0])[0])))

def spectra(src):
    """ yields {'Ka': npz, 'Kb': npz} per spectrum, sorted by index, from a batch folder or zip """
    if src.endswith('.zip'):
        zf = zipfile.ZipFile(src)
        ka = sorted(n for n in zf.namelist() if re.search(r'spec_\d+_Ka\.npz$', n))
        for n in ka:
            yield {w: np.load(io.BytesIO(zf.read(n.replace('_Ka.npz', f'_{w}.npz')))) for w in ('Ka', 'Kb')}
    else:
        for f in sorted(glob.glob(os.path.join(src, 'spec_*_Ka.npz'))):
            yield {w: np.load(f.replace('_Ka.npz', f'_{w}.npz')) for w in ('Ka', 'Kb')}

def new_dir(d):
    """ d, or d_v2, d_v3, ... whichever does not exist yet """
    v, out = 1, d
    while os.path.exists(out):
        v += 1; out = f'{d}_v{v}'
    os.makedirs(out); return out

if __name__ == '__main__':
    fn = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'noise_inputs.txt')
    inp = read_inputs(fn)
    path = os.path.expanduser(inp['path'])
    src = batches(path, inp.get('files', 'all'))
    snr_p, snr_w = snr_list(inp['snr_poisson']), snr_list(inp.get('snr_white', 'none'))
    draws, seed = int(inp.get('draws', 1)), int(inp.get('seed', 0))
    out_root = os.path.expanduser(inp.get('out', os.path.join(path, 'noisy')))
    print(f'{len(src)} batches, snr_poisson {snr_p}, snr_white {snr_w}, {draws} draws, seed {seed} -> {out_root}')
    for b, s in src.items():
        specs = list(spectra(s))
        nbins = len(specs[0]['Ka']['clean']) + len(specs[0]['Kb']['clean'])
        for p in snr_p:
            N = p**2                                                   # total photons, all lines
            for wsnr in snr_w:
                sigma = N/(wsnr*np.sqrt(nbins))                       # 0 for snr_white none
                out = new_dir(os.path.join(out_root, b, f'snrP{p:g}_snrW{wsnr:g}_s{seed}'))
                for wi, w in enumerate(('Ka', 'Kb')):
                    clean, noisy, idx, ne, te = [], [], [], [], []
                    for sp in specs:
                        z = sp[w]; k, cf = int(z['index']), float(z['counts'])
                        noisy.append([add_noise(z['clean'].astype(float), cf, N, sigma,
                                                np.random.default_rng([seed, int(z['seed']), k, j, wi])) for j in range(draws)])
                        clean.append(z['clean']*(N/cf)); idx.append(k); ne.append(float(z['ne'])); te.append(float(z['te']))
                    noisy = np.array(noisy)
                    with open(os.path.join(out, f'{w}.npz'), 'xb') as f:          # 'x': fails rather than overwrite
                        np.savez_compressed(f, noisy=noisy.astype(np.float16 if np.abs(noisy).max() < 6e4 else np.float32),
                                            clean=np.array(clean, dtype=np.float32), index=np.array(idx), ne=np.array(ne),
                                            te=np.array(te), N=N, sigma=sigma, nbins=nbins, snr_poisson=p, snr_white=wsnr,
                                            E0=z['E0'], dlnE=z['dlnE'], segments=z['segments'], seed=seed,
                                            gen_seed=int(z['seed']), source=os.path.abspath(s))
                shutil.copy(fn, os.path.join(out, 'noise_inputs.txt'))
                print(f'{b}: snr_poisson {p:g} (N = {N:g}), snr_white {wsnr:g} (sigma = {sigma:.3g}/bin), '
                      f'{len(specs)} spectra x {draws} draws -> {out}', flush=True)
