import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.signal import welch

# Chargement des données prétraitées
REPO = Path(__file__).resolve().parents[1]
data_file = np.load(REPO / "data" / "processed" / "processed_dataset.npz")
X = data_file["data"]     # (fenêtres, 2, 500)
y = data_file["label"]    # 0~3
fs = 250
freqs = [10, 12, 15, 18]

# Une sous-figure par fréquence : moyenne de la densité spectrale de O1 sur toutes les fenêtres de la classe
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for k, (ax, f_target) in enumerate(zip(axes.flat, freqs)):
    f, psd = welch(X[y == k, 0, :], fs=fs, nperseg=X.shape[-1], axis=-1)
    ax.plot(f, psd.mean(axis=0))
    ax.axvline(f_target, color='r', ls='--', label=f"{f_target}Hz")
    ax.axvline(2 * f_target, color='r', ls=':', label=f"{2*f_target}Hz (2nd harmonic)")
    ax.set_xlim(0, 45)
    ax.set_title(f"Target {f_target} Hz (O1)")
    ax.legend(fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("Frequency (Hz)")
for ax in axes[:, 0]:
    ax.set_ylabel("PSD")
fig.suptitle("Power Spectrum Density")
plt.tight_layout()
plt.savefig(REPO / "data" / "processed" / "psd.png", dpi=120)
plt.show()
print("✅ Spectre tracé (data/processed/psd.png) : vérifier la présence d'un pic aux pointillés rouges")
