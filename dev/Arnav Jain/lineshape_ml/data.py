"""Load the 10 batch zips (10,000 clean spectra) and cache them as one compact array file."""
import io, re, zipfile, glob, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(HERE, '..', 'lineshape_data')
CACHE = os.path.join(HERE, 'artifacts', 'clean_spectra.npz')
ION = ['H-like', 'He-like', 'Li-like']          # comp_ions H, He, Li  (charge-state stages of oxygen)


def _load_zip(path):
    zf = zipfile.ZipFile(path)
    names = sorted(n for n in zf.namelist() if re.search(r'spec_\d+_Ka\.npz$', n))
    out = dict(clean=[], ne=[], te=[], frac=[], share=[], counts=[], wcounts=[], batch=[], idx=[])
    b = int(re.findall(r'batch(\d+)', os.path.basename(path))[0])
    for n in names:
        ka = np.load(io.BytesIO(zf.read(n)))
        kb = np.load(io.BytesIO(zf.read(n.replace('_Ka', '_Kb'))))
        out['clean'].append(np.concatenate([ka['clean'], kb['clean']]).astype(np.float32))
        out['ne'].append(float(ka['ne'])); out['te'].append(float(ka['te']))
        out['frac'].append(ka['frac_H_He_Li'])
        # photons contributed by each ion stage inside the two windows (Ka + Kb)
        out['share'].append(ka['comps'].astype(np.float64).sum(1) + kb['comps'].astype(np.float64).sum(1))
        out['counts'].append(float(ka['counts']))                 # photons the clean spectrum is normalised to
        out['wcounts'].append(float(ka['window_counts']) + float(kb['window_counts']))
        out['batch'].append(b); out['idx'].append(int(ka['index']))
        if len(out['clean']) == 1:
            out['n_ka'] = ka['clean'].shape[0]
    return {k: np.array(v) for k, v in out.items()}


def build_cache():
    paths = sorted(glob.glob(os.path.join(DATA_DIR, 'batch*_Ox_K.zip')))
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_load_zip, paths))
    n_ka = int(parts[0]['n_ka'])
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != 'n_ka'}
    d['n_ka'] = n_ka
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **d)
    return d


def load(rebuild=False):
    if rebuild or not os.path.exists(CACHE):
        return build_cache()
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}
