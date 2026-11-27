import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "simulated" / "sim_raw_eeg.npz"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ========= Paramètres, identiques à ceux du programme de stimulation SSVEP_offline_acquire.py =========
fs = 250          # fréquence d'échantillonnage
cue_dur = 1       # cadre rouge d'indication : 1 s
stim_dur = 6      # une stimulation : 6 s
rest_dur = 2      # repos : 2 s
n_repeat = 10     # 10 fois par fréquence → 40 essais
ch_names = ["O1", "O2"]   # seulement les deux canaux O1/O2
n_chan = len(ch_names)
# triggers : 1=10Hz, 2=12Hz, 3=15Hz, 4=18Hz
trigger_codes = {1:10, 2:12, 3:15, 4:18}

rng = np.random.default_rng(42)

# Ordre aléatoire : à chaque tour, les 4 fréquences une fois chacune, mélangées dans le tour (comme le programme de stimulation)
codes = []
for _ in range(n_repeat):
    block = [1, 2, 3, 4]
    rng.shuffle(block)
    codes += block

# Durée totale : 2 s au début + chaque essai (indication + stimulation + repos)
lead = 2
total_time = lead + len(codes) * (cue_dur + stim_dur + rest_dur)
n_samples = int(fs * total_time)
t = np.arange(n_samples) / fs

# Horodatage : simule l'horloge LSL (à partir d'une origine arbitraire)
t0 = 1000.0
eeg_ts = t0 + t

# ========= Bruit de fond (en microvolts µV) =========
# bruit blanc + dérive basse fréquence de type 1/f + rythme alpha vers 10 Hz + interférence secteur 50 Hz
eeg = 4.0 * rng.standard_normal((n_chan, n_samples))
eeg += np.cumsum(rng.standard_normal((n_chan, n_samples)), axis=1) * 0.05   # dérive basse fréquence
alpha_amp = 1.5 * (1 + 0.5 * np.sin(2 * np.pi * 0.1 * t))
eeg += alpha_amp * np.sin(2 * np.pi * 9.5 * t + rng.uniform(0, 2*np.pi, (n_chan, 1)))
eeg += 3.0 * np.sin(2 * np.pi * 50 * t)

# ========= Ajout de la réponse SSVEP dans chaque essai =========
marker_codes, marker_ts = [], []
start_t = lead
for code in codes:
    freq = trigger_codes[code]
    stim_start = start_t + cue_dur
    stim_end = stim_start + stim_dur
    i0, i1 = int(stim_start * fs), int(stim_end * fs)

    # la réponse n'apparaît qu'après une latence visuelle d'environ 0,1 s
    lag = int(0.1 * fs)
    tt = t[i0 + lag:i1]
    # fondamentale + 2e harmonique, phase légèrement différente entre O1 et O2
    for ch in range(n_chan):
        phase = 0.3 * ch
        eeg[ch, i0 + lag:i1] += (1.5 * np.sin(2 * np.pi * freq * tt + phase)
                                 + 0.6 * np.sin(2 * np.pi * 2 * freq * tt + phase))

    # triggers : début = code, fin = 0
    marker_codes += [code, 0]
    marker_ts += [eeg_ts[i0], eeg_ts[i1]]

    start_t = stim_end + rest_dur

# marqueur de fin d'expérience
marker_codes.append(99)
marker_ts.append(eeg_ts[-1])

# Sauvegarde : même format exactement que les données réelles enregistrées par record_session.py
np.savez(OUT, eeg=eeg, eeg_ts=eeg_ts,
         marker_codes=np.asarray(marker_codes), marker_ts=np.asarray(marker_ts),
         fs=fs, ch_names=np.asarray(ch_names))
print(f"✅ Données EEG brutes simulées générées, fichier : {OUT}")
print(f"EEG {eeg.shape}, {len(codes)} essais au total, ordre : {codes}")
