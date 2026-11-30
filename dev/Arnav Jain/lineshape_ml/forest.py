"""Random-forest models: (A) one forest for everything, (B) two-stage = classifier -> specialist forests."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier


def _rf(n=150, seed=0):
    return RandomForestRegressor(n_estimators=n, max_features=0.3, n_jobs=-1, random_state=seed)


class SingleForest:
    """One multi-output random forest -> (log ne, log Te, 3 photon shares); stage derived from the shares."""
    def __init__(self, n=150, seed=0):
        self.m = _rf(n, seed)

    def fit(self, X, Y, dom=None):
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-9          # standardise so every target counts equally
        self.m.fit(X, (Y - self.mu) / self.sd)
        return self

    def predict(self, X):
        P = self.m.predict(X) * self.sd + self.mu
        return P, P[:, 2:].argmax(1)


class TwoStageForest:
    """Stage 1: random-forest CLASSIFIER picks the dominant charge stage (H-/He-/Li-like).
    Stage 2: one specialist random forest per stage, trained only on spectra of that stage.
    soft=True blends the specialists by the classifier's probabilities (safer near stage boundaries);
    soft=False uses only the specialist of the predicted stage; oracle uses the TRUE stage (upper bound, diagnostics only)."""
    def __init__(self, n=150, seed=0):
        self.n, self.seed = n, seed

    def fit(self, X, Y, dom):
        self.mu, self.sd = Y.mean(0), Y.std(0) + 1e-9
        self.clf = RandomForestClassifier(n_estimators=self.n, max_features='sqrt', class_weight='balanced',
                                          n_jobs=-1, random_state=self.seed).fit(X, dom)
        self.spec = {}
        for c in self.clf.classes_:
            i = dom == c
            self.spec[c] = _rf(self.n, self.seed).fit(X[i], (Y[i] - self.mu) / self.sd)
        return self

    def predict(self, X, mode='soft', dom_true=None):
        proba = self.clf.predict_proba(X)
        outs = np.stack([self.spec[c].predict(X) for c in self.clf.classes_], 1) * self.sd + self.mu   # (n, C, 5)
        if mode == 'soft':
            P = (proba[:, :, None] * outs).sum(1)
        elif mode == 'hard':
            P = outs[np.arange(len(X)), proba.argmax(1)]
        else:
            P = outs[np.arange(len(X)), dom_true]
        return P, self.clf.classes_[proba.argmax(1)]
