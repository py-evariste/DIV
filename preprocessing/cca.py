"""
Classification SSVEP par CCA

Principe : pour chaque fréquence candidate, on construit des signaux de référence (sin et cos de la fondamentale
et des harmoniques), puis on calcule la corrélation canonique entre un segment d'EEG et chaque groupe de
références ; la fréquence au coefficient le plus élevé est la réponse.
Aucun entraînement n'est nécessaire : la méthode s'applique directement aux données réelles.

Utilisation (évaluation sur un jeu de données simulé ou réel) :
    python cca.py ../data/processed/dataset.npz
"""

import sys
from pathlib import Path
import numpy as np

import config


def reference_signals(freq, n_samples, fs=config.FS, n_harmonics=config.N_HARMONICS):
    """
    Signaux de référence
    Renvoie un tableau de forme (2*n_harmonics, n_samples) : sin(2πhft), cos(2πhft), h = 1..n_harmonics
    """
    t = np.arange(n_samples) / fs
    refs = []
    for h in range(1, n_harmonics + 1):
        refs.append(np.sin(2 * np.pi * h * freq * t))
        refs.append(np.cos(2 * np.pi * h * freq * t))
    return np.array(refs)


def canonical_corr(X, Y):
    """
    Plus grande corrélation canonique entre X et Y.
    X : (canaux, échantillons)    Y : (signaux de référence, échantillons)
    """
    Xc = X - X.mean(axis=1, keepdims=True)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    # après décomposition QR, les cosinus des angles entre les deux bases orthonormées sont les corrélations canoniques
    qx, _ = np.linalg.qr(Xc.T)
    qy, _ = np.linalg.qr(Yc.T)
    s = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(s[0], 0, 1))


class CCAClassifier:
    """
    Classifieur CCA

    threshold : si les quatre coefficients sont sous le seuil, renvoie None
    (l'utilisateur ne regarde aucun carré → la souris ne bouge pas).
    """

    def __init__(self, freqs=config.FREQS, fs=config.FS,
                 n_harmonics=config.N_HARMONICS, threshold=None):
        self.freqs = list(freqs)
        self.fs = fs
        self.n_harmonics = n_harmonics
        self.threshold = threshold
        self._refs = {}

    def _get_refs(self, n_samples):
        if n_samples not in self._refs:
            self._refs[n_samples] = [
                reference_signals(f, n_samples, self.fs, self.n_harmonics)
                for f in self.freqs
            ]
        return self._refs[n_samples]

    def scores(self, eeg):
        """Coefficients pour chaque fréquence"""
        refs = self._get_refs(eeg.shape[-1])
        return np.array([canonical_corr(eeg, r) for r in refs])

    def predict_one(self, eeg):
        """
        Retourne l'indice de classe (0..3), ou None si le maximum est sous le seuil.
        """
        sc = self.scores(eeg)
        k = int(np.argmax(sc))
        if self.threshold is not None and sc[k] < self.threshold:
            return None
        return k

    def predict(self, X):
        """X : (N, canaux, échantillons) → (N,) indices de classe"""
        return np.array([int(np.argmax(self.scores(x))) for x in X])


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "data" / "processed" / "dataset.npz"
    path = sys.argv[1] if len(sys.argv) > 1 else default
    d = np.load(path)
    # compatible avec les deux formats : dataset.py produit (X, y), simulation/preprocess.py produit (data, label)
    X = d["X"] if "X" in d else d["data"]
    y = d["y"] if "y" in d else d["label"]

    clf = CCAClassifier()
    y_pred = clf.predict(X)

    acc = (y_pred == y).mean()
    cm = confusion_matrix(y, y_pred, len(config.FREQS))

    print(f"Précision CCA : {acc:.3f} ({len(y)} fenêtres de {config.WINDOW_SEC:g} s)")
    print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
    header = "        " + "".join(f"{f:>6}Hz" for f in config.FREQS)
    print(header)
    for f, row in zip(config.FREQS, cm):
        print(f"{f:>5}Hz " + "".join(f"{v:>8}" for v in row))
