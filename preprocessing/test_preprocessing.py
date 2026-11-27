import numpy as np
import matplotlib.pyplot as plt

from preprocessing import preprocess_eeg


# ==========================================
# Paramètres
# ==========================================

# Fréquence d'échantillonnage : 250 Hz
FS = 250

# Durée du signal : 2 secondes
DURATION = 2

# Axe temporel
t = np.arange(
    0,
    DURATION,
    1 / FS
)


# ==========================================
# Signal EEG de test temporaire
# ==========================================

# Graine aléatoire fixe, pour obtenir le même résultat à chaque exécution
np.random.seed(42)


# Canal O1
# 10 Hz : fréquence SSVEP principale
# 20 Hz : deuxième harmonique
# bruit aléatoire : simule le bruit de l'EEG
o1 = (
    1.0 * np.sin(2 * np.pi * 10 * t)
    + 0.3 * np.sin(2 * np.pi * 20 * t)
    + 0.8 * np.random.randn(len(t))
)


# Canal O2
# amplitude et phase légèrement différentes,
# pour simuler la différence entre les canaux O1 et O2
o2 = (
    0.9 * np.sin(2 * np.pi * 10 * t + 0.3)
    + 0.25 * np.sin(2 * np.pi * 20 * t)
    + 0.8 * np.random.randn(len(t))
)


# Regrouper O1 et O2
# forme des données : (2 canaux, 500 échantillons)
eeg = np.stack([o1, o2])


print("EEG brut :")
print(eeg.shape)


# ==========================================
# Prétraitement de l'EEG
# ==========================================

processed = preprocess_eeg(
    eeg,
    fs=FS
)


print("EEG prétraité :")
print(processed.shape)


# ==========================================
# Visualisation
# ==========================================

plt.figure(figsize=(10, 5))


# Signal O1 brut
plt.plot(
    t,
    eeg[0],
    label="O1 brut",
    alpha=0.5
)


# Signal O1 prétraité
plt.plot(
    t,
    processed[0],
    label="O1 prétraité"
)


# Axe X : temps
plt.xlabel("Temps (s)")

# Axe Y : amplitude
plt.ylabel("Amplitude")

# Titre de la figure
plt.title("Prétraitement du signal EEG")

# Afficher la légende
plt.legend()

# Ajuster automatiquement la mise en page
plt.tight_layout()

# Afficher la figure
plt.show()
# ==========================================
# Analyse fréquentielle FFT
# ==========================================

# FFT du signal O1 brut
fft_raw = np.fft.rfft(eeg[0])

# FFT du signal O1 prétraité
fft_processed = np.fft.rfft(processed[0])

# Axe des fréquences correspondant
frequencies = np.fft.rfftfreq(
    len(eeg[0]),
    d=1 / FS
)

# Amplitude de la FFT
amplitude_raw = np.abs(fft_raw)
amplitude_processed = np.abs(fft_processed)


# ==========================================
# Tracé du spectre
# ==========================================

plt.figure(figsize=(10, 5))

# Spectre de l'EEG brut
plt.plot(
    frequencies,
    amplitude_raw,
    label="O1 brut",
    alpha=0.5
)

# Spectre de l'EEG prétraité
plt.plot(
    frequencies,
    amplitude_processed,
    label="O1 prétraité"
)

# On n'observe que 0–60 Hz
plt.xlim(0, 60)

plt.xlabel("Fréquence (Hz)")
plt.ylabel("Amplitude")

plt.title(
    "Spectre fréquentiel du signal EEG"
)

plt.legend()
plt.tight_layout()

plt.show()
