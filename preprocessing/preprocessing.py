import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend, iirnotch, filtfilt

# Les paramètres de filtrage sont tous lus dans config.py
import config


# ============================================================
# Vérification des données EEG
# ============================================================

def check_eeg(eeg):
    """
    Vérifier le format et la validité des données EEG.

    Format attendu :
        (canaux, échantillons)

    Exemple :
        (2, 500) -> O1, O2
    """

    eeg = np.asarray(eeg, dtype=np.float64)

    # Vérifier les dimensions
    if eeg.ndim != 2:
        raise ValueError(
            "EEG doit avoir la forme (canaux, échantillons)"
        )

    # Vérifier NaN et Inf
    if not np.isfinite(eeg).all():
        raise ValueError(
            "EEG contient NaN ou Inf"
        )

    return eeg


# ============================================================
# Filtre passe-bande
# ============================================================

def bandpass_filter(
    eeg,
    fs,
    lowcut=config.LOWCUT,
    highcut=config.HIGHCUT,
    order=4
):
    """
    Appliquer un filtre passe-bande Butterworth.
    """

    # Vérifier que la fréquence haute est inférieure
    # à la fréquence de Nyquist.
    if highcut >= fs / 2:
        raise ValueError(
            "highcut doit être inférieur à fs/2"
        )

    # Création du filtre Butterworth en format SOS
    sos = butter(
        order,
        [lowcut, highcut],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    # Filtrage aller-retour pour éviter
    # le décalage de phase.
    filtered = sosfiltfilt(
        sos,
        eeg,
        axis=-1
    )

    return filtered


# ============================================================
# Suppression des artefacts
# ============================================================

def artifact_processing(eeg, fs):
    """
    Traitement des artefacts EEG.

    IMPORTANT :
    Cette fonction est réservée pour les données EEG réelles.
    La méthode sera choisie après l'arrivée du matériel
    et l'observation des vrais signaux.
    """

    # TODO :
    # À définir après l'acquisition des vrais EEG.

    # Possibilités futures :
    #
    # - mouvements des yeux
    # - clignements
    # - activité musculaire
    # - mouvements de la tête
    # - mauvais contact des électrodes
    # - fenêtres anormales

    return eeg


# ============================================================
# Filtre Notch
# ============================================================

def notch_processing(eeg, fs, freq=config.NOTCH_FREQ, quality=30):
    """
    Filtre Notch pour supprimer l'interférence du secteur.

    50 Hz en France
    """

    # Vérifier que la fréquence est inférieure à Nyquist
    if freq >= fs / 2:
        return eeg

    b, a = iirnotch(freq, quality, fs=fs)

    # Filtrage aller-retour, sans décalage de phase
    return filtfilt(b, a, eeg, axis=-1)


# ============================================================
# Pipeline principal
# ============================================================

def preprocess_eeg(
    eeg,
    fs=config.FS,
    use_notch=True,
    use_artifact_processing=False
):
    """
    Pipeline principal de prétraitement EEG.

    Entrée :
        eeg : (canaux, échantillons)

        fs : fréquence d'échantillonnage

    Sortie :
        EEG prétraité
    """

    # --------------------------------------------------------
    # Étape 1 : Vérification
    # --------------------------------------------------------

    eeg = check_eeg(eeg)


    # --------------------------------------------------------
    # Étape 2 : Detrend (suppression de la tendance linéaire)
    # --------------------------------------------------------

    eeg = detrend(
        eeg,
        axis=-1,
        type="linear"
    )


    # --------------------------------------------------------
    # Étape 3 : Filtre passe-bande
    # --------------------------------------------------------

    eeg = bandpass_filter(
        eeg,
        fs=fs,
        lowcut=config.LOWCUT,
        highcut=config.HIGHCUT,
        order=4
    )


    # --------------------------------------------------------
    # Étape 4 : Filtre Notch 50 Hz (activé par défaut)
    # --------------------------------------------------------

    if use_notch:
        eeg = notch_processing(
            eeg,
            fs,
            freq=config.NOTCH_FREQ
        )


    # --------------------------------------------------------
    # Étape 5 : Traitement des artefacts (optionnel pour l'instant)
    # --------------------------------------------------------

    if use_artifact_processing:
        eeg = artifact_processing(
            eeg,
            fs
        )


    # --------------------------------------------------------
    # Sortie
    # --------------------------------------------------------

    return eeg


# ============================================================
# Traitement d'un dataset complet
# ============================================================

def preprocess_dataset(
    X,
    fs=config.FS,
    use_notch=True,
    use_artifact_processing=False
):
    """
    Prétraiter plusieurs fenêtres EEG.

    Format attendu :

        X.shape =
        (N, canaux, échantillons)

    Exemple :

        (2000, 2, 500)
    """

    X = np.asarray(X)

    if X.ndim != 3:
        raise ValueError(
            "X doit avoir la forme (N, canaux, échantillons)"
        )

    processed = []

    # Traiter chaque fenêtre EEG
    for eeg in X:

        eeg_processed = preprocess_eeg(
            eeg,
            fs=fs,
            use_notch=use_notch,
            use_artifact_processing=use_artifact_processing
        )

        processed.append(eeg_processed)

    return np.stack(processed)
