"""
Construction du dataset

Entrée : le fichier d'enregistrement d'une session (produit par record_session.py ou simulate_EEG.py)
Traitement :
    1. Prétraitement de l'EEG continu complet (filtrer avant de découper, pour éviter les effets de bord
       sur des fenêtres courtes)
    2. Repérage de chaque essai à partir des triggers (commence à 1~4, se termine au marqueur suivant
       (0, 99 ou le 1~4 suivant), 6 s au maximum)
    3. Suppression des 0,5 premières secondes de chaque essai, puis découpage en fenêtres glissantes
       de 2 s avec un pas de 0,5 s
Sortie :
    X        (fenêtres, canaux, 500)
    y        (fenêtres,)  classe 0~3, correspondant à FREQS = [10, 12, 15, 18]
    trial_id (fenêtres,)  essai d'origine de la fenêtre, utilisé pour séparer entraînement et test

Utilisation :
    python dataset.py ../data/simulated/sim_raw_eeg.npz ../data/processed/dataset.npz
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
from pathlib import Path
import numpy as np

import config
from preprocessing import preprocess_eeg

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Tolérance sur la fin d'un essai (secondes) : le programme de stimulation n'envoie le 0 qu'après le flip
# de la dernière image, donc le 0 arrive environ 1 image avant 6,0 s (≈ 4 ms à 240 Hz) ; sans tolérance,
# chaque essai perdrait une fenêtre
END_TOL_SEC = 0.01


def find_trials(marker_codes, marker_ts, stim_duration=config.STIM_DURATION):
    """
    Trouver les essais à partir des triggers.
    Renvoie (début, fin, fréquence) pour chaque essai.
    """
    trials = []
    for i, code in enumerate(marker_codes):
        if code not in config.TRIGGER_TO_FREQ:
            continue
        start = marker_ts[i]
        # Fin : premier marqueur suivant (0 = fin du clignotement, 99 = sortie anticipée par Échap,
        # ou le 1~4 de l'essai suivant), sans dépasser la durée standard de stimulation ;
        # s'il n'y a pas de marqueur suivant, on prend la durée standard
        end = start + stim_duration
        if i + 1 < len(marker_codes):
            end = min(end, marker_ts[i + 1])
        trials.append((start, end, config.TRIGGER_TO_FREQ[code]))
    return trials


def make_windows(eeg, eeg_ts, trials, fs=config.FS,
                 window_sec=config.WINDOW_SEC, step_sec=config.STEP_SEC,
                 skip_sec=config.SKIP_SEC):
    """
    Découper chaque essai en fenêtres glissantes.
    """
    win = int(round(window_sec * fs))
    step = int(round(step_sec * fs))

    X, y, trial_id = [], [], []
    for k, (start, end, freq) in enumerate(trials):
        # temps LSL → indice d'échantillon
        i0 = np.searchsorted(eeg_ts, start + skip_sec)
        i1 = np.searchsorted(eeg_ts, end + END_TOL_SEC)
        for s in range(i0, i1 - win + 1, step):
            X.append(eeg[:, s:s + win])
            y.append(config.FREQS.index(freq))
            trial_id.append(k)

    if not X:
        raise ValueError(f"❌ Tous les essais ({len(trials)} au total) sont trop courts pour une fenêtre de {window_sec:g} s")
    return np.stack(X), np.asarray(y), np.asarray(trial_id)


def build_dataset(session_file):
    """
    Charger un enregistrement et produire (X, y, trial_id).
    """
    d = np.load(session_file)
    fs = float(d["fs"])
    if int(round(fs)) != config.FS:
        print(f"⚠ La fréquence d'échantillonnage de l'enregistrement ({fs}) diffère de config.FS={config.FS}")

    # sélection par nom des canaux de config.CH_NAMES (par ex. enobio_to_lsl.py --raw enregistre CH1~CH8)
    eeg = d["eeg"]
    if "ch_names" in d:
        names = [str(c) for c in d["ch_names"]]
        missing = [c for c in config.CH_NAMES if c not in names]
        if missing:
            raise ValueError(f"❌ Canaux {missing} absents de l'enregistrement ; le fichier contient {names}. "
                             f"N'utilisez pas --raw avec enobio_to_lsl.py pendant l'enregistrement")
        eeg = eeg[[names.index(c) for c in config.CH_NAMES]]

    # prétraiter d'abord tout le signal continu
    eeg = preprocess_eeg(eeg, fs=fs)

    trials = find_trials(d["marker_codes"], d["marker_ts"])
    if not trials:
        raise ValueError(f"❌ Aucun trigger 1~4 trouvé (marqueurs du fichier : {np.unique(d['marker_codes']).tolist()}) ; "
                         f"vérifiez que record_session.py a bien reçu les marqueurs du programme de stimulation")
    return make_windows(eeg, d["eeg_ts"], trials, fs=int(round(fs)))


def source_name(session_file):
    """Origine des données : chemin de l'enregistrement relatif à la racine du projet (chemin d'origine s'il est hors du projet)"""
    try:
        return Path(session_file).resolve().relative_to(DATA_DIR.parent).as_posix()
    except ValueError:
        return str(session_file)


def split_by_trial(X, y, trial_id, test_ratio=0.25, seed=0):
    """
    Séparer train / test par essai.
    Les fenêtres d'un même essai restent toutes du même côté ; sinon des fenêtres voisines, qui se recouvrent
    fortement, gonfleraient artificiellement la précision de test.
    Les essais de test sont tirés proportionnellement dans chaque classe.
    """
    rng = np.random.default_rng(seed)
    test_trials = []
    for c in np.unique(y):
        ids = np.unique(trial_id[y == c])
        rng.shuffle(ids)
        n_test = max(1, int(round(len(ids) * test_ratio)))
        test_trials.extend(ids[:n_test])

    test_mask = np.isin(trial_id, test_trials)
    return (X[~test_mask], y[~test_mask], trial_id[~test_mask],
            X[test_mask], y[test_mask], trial_id[test_mask])


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR / "simulated" / "sim_raw_eeg.npz"
    dst = sys.argv[2] if len(sys.argv) > 2 else DATA_DIR / "processed" / "dataset.npz"

    X, y, trial_id = build_dataset(src)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    # source : enregistrement d'origine des données (data/simulated/... = données simulées), repris dans le rapport d'evaluate.py
    np.savez(dst, X=X, y=y, trial_id=trial_id, freqs=np.asarray(config.FREQS),
             source=source_name(src))
    print(f"✅ Dataset sauvegardé dans {dst}")
    print(f"X {X.shape}, {len(np.unique(trial_id))} essais, "
          f"fenêtres par classe {np.bincount(y, minlength=len(config.FREQS)).tolist()}")
