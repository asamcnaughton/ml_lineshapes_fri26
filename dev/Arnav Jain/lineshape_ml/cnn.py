"""1D CNN (multi-task: log ne, log Te, photon shares, dominant stage) trained on FRESH noise every epoch."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .features import featurize
from .noise import sample_noise_levels, make_noisy_mixed

REBIN = 2
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def prep(noisy, n_ka, N, scale):
    """Feature array for the net, roughly unit-scale. 'log' = log10 fraction (floor 0.5 photon), 'linear' = fraction*50."""
    x = featurize(noisy, n_ka, N, REBIN, scale)
    x = (x + 4.0) / 1.5 if scale == 'log' else x * 50.0
    return torch.tensor(x, dtype=torch.float32), torch.tensor(np.log10(np.maximum(N, 1)) / 3, dtype=torch.float32)


class Net(nn.Module):
    def __init__(self, L, n_out=5, n_cls=3, width=1):
        super().__init__()
        ch = [1] + [int(c * width) for c in (32, 64, 96, 128)]
        self.conv = nn.ModuleList([nn.Conv1d(ch[i], ch[i + 1], 7 if i == 0 else 5, padding=3 if i == 0 else 2) for i in range(4)])
        self.bn = nn.ModuleList([nn.BatchNorm1d(c) for c in ch[1:]])
        with torch.no_grad():
            flat = self._feat(torch.zeros(2, 1, L)).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat + 1, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.GELU())
        self.reg, self.cls = nn.Linear(128, n_out), nn.Linear(128, n_cls)

    def _feat(self, x):
        for c, b in zip(self.conv, self.bn):
            x = F.max_pool1d(F.gelu(b(c(x))), 2)
        return x.flatten(1)

    def forward(self, x, logN):
        h = self.fc(torch.cat([self._feat(x.unsqueeze(1)), logN[:, None]], 1))
        return self.reg(h), self.cls(h)


def train(clean, counts, Y, dom, n_ka, scale='log', epochs=60, bs=128, seed=0, log=print, width=1):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mu, sd = Y.mean(0), Y.std(0) + 1e-9
    Yt = torch.tensor((Y - mu) / sd, dtype=torch.float32); dt = torch.tensor(dom)
    L = prep(clean[:2], n_ka, np.array([1e4, 1e4]), scale)[0].shape[1]
    net = Net(L, width=width).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(clean) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for ep in range(epochs):
        P, W = sample_noise_levels(len(clean), rng)
        noisy, N = make_noisy_mixed(clean, counts, P, W, rng)
        X, lN = prep(noisy, n_ka, N, scale)
        perm = torch.randperm(len(clean)); net.train(); tot = 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2: continue
            r, c = net(X[b].to(DEV), lN[b].to(DEV))
            loss = F.smooth_l1_loss(r, Yt[b].to(DEV), beta=0.5) + 0.3 * F.cross_entropy(c, dt[b].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        if ep % 10 == 0 or ep == epochs - 1:
            log(f'  [cnn-{scale}] epoch {ep + 1}/{epochs} train loss {tot / len(clean):.4f}')
    net.eval(); net.mu, net.sd, net.scale, net.n_ka, net.width = mu, sd, scale, n_ka, width
    return net


@torch.no_grad()
def predict(net, noisy, N):
    X, lN = prep(noisy, net.n_ka, N, net.scale)
    r, c = [], []
    for i in range(0, len(X), 512):
        a, b = net(X[i:i + 512].to(DEV), lN[i:i + 512].to(DEV))
        r.append(a.cpu().numpy()); c.append(b.cpu().numpy())
    return np.concatenate(r) * net.sd + net.mu, np.concatenate(c).argmax(1)
