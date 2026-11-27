"""
Enregistre une session : reçoit en même temps le flux EEG et le flux de triggers, et les sauvegarde dans un fichier .npz.

Ordre de lancement :
    1. Ouvrir NIC, connecter l'Enobio, puis lancer python acquisition/enobio_to_lsl.py (sans casque : fake_nic.py d'abord)
    2. python acquisition/record_session.py s01   (démarre l'enregistrement ; s01 est le numéro du sujet)
    3. Lancer SSVEP_offline_acquire.py     (programme de stimulation : attend la barre d'espace, envoie 99 à la fin)
    (les étapes 2 et 3 peuvent être inversées : le script d'enregistrement attend le programme de stimulation)
Arrêt et sauvegarde à la réception du trigger 99 (fin de l'expérience) ou sur Ctrl+C.
Un fichier existant n'est jamais écrasé : le nouveau est renommé session_s01_2.npz, session_s01_3.npz ...
Une alerte est affichée si aucun EEG n'arrive pendant plus de 2 s ; à la sauvegarde, les interruptions de l'EEG
et les essais concernés sont listés.

Les horodatages des deux flux viennent de l'horloge LSL : ils sont donc directement alignés, puis découpés
par preprocessing/dataset.py.

Format du fichier de sortie (identique aux données simulées produites par simulation/simulate_EEG.py) :
    eeg          (canaux, échantillons)
    eeg_ts       (échantillons,)   instant LSL de chaque échantillon
    marker_codes (marqueurs,)      0=fin, 1~4=fréquence cible, 99=fin de l'expérience
    marker_ts    (marqueurs,)      instant LSL de chaque marqueur
    fs           fréquence d'échantillonnage
    ch_names     noms des canaux

Dépendances : pip install pylsl numpy
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
import time
from pathlib import Path
import numpy as np
from pylsl import StreamInlet, resolve_byprop

END_CODE = 99
NO_EEG_WARN_SEC = 2.0     # alerte si aucun EEG n'est reçu pendant cette durée


def find_stream(stream_type, hint, name=None):
    """Cherche jusqu'à trouver. Chaque essai n'attend qu'1 s pour que Ctrl+C réagisse tout de suite ;
    rappel toutes les 10 s. Si name est donné, la recherche se fait par nom (NIC peut aussi publier
    son propre flux LSL de type EEG : on évite ainsi d'enregistrer le mauvais)."""
    t_hint = time.monotonic()
    while True:
        if name:
            found = resolve_byprop("name", name, timeout=1)
        else:
            found = resolve_byprop("type", stream_type, timeout=1)
        if found:
            return found[0]
        if time.monotonic() - t_hint >= 10:
            print(hint)
            t_hint = time.monotonic()


def free_name(raw_dir, subject):
    """N'écrase jamais un fichier : si session_s01.npz existe, utilise session_s01_2.npz, et ainsi de suite."""
    out_file = raw_dir / f"session_{subject}.npz"
    k = 2
    while out_file.exists():
        out_file = raw_dir / f"session_{subject}_{k}.npz"
        k += 1
    return out_file


def report_gaps(eeg_ts, fs, codes, mk_ts):
    """À la sauvegarde, cherche les interruptions dans l'axe temporel de l'EEG (écart entre échantillons voisins
    > 3 périodes d'échantillonnage) et liste les essais concernés."""
    ts = np.asarray(eeg_ts)
    idx = np.flatnonzero(np.diff(ts) > 3 / fs)
    if len(idx) == 0:
        return
    print(f"!!!!!! Attention : l'EEG présente {len(idx)} interruption(s) (aucune donnée EEG pendant ces périodes) :")
    # un essai va d'un marqueur 1~4 jusqu'au 0 suivant (ou au marqueur suivant)
    trials = []
    for i, (c, t) in enumerate(zip(codes, mk_ts)):
        if 1 <= c <= 4:
            t_end = mk_ts[i + 1] if i + 1 < len(mk_ts) else ts[-1]
            trials.append((len(trials) + 1, c, t, t_end))
    for i in idx:
        g0, g1 = ts[i], ts[i + 1]
        hit = [f"n° {n} (trigger {c})" for n, c, t0, t1 in trials if t0 < g1 and t1 > g0]
        print(f"   Interruption de {g1 - g0:.1f} s : de {g0 - ts[0]:.1f} à {g1 - ts[0]:.1f} s de l'enregistrement"
              f" (temps LSL {g0:.3f} ~ {g1:.3f})"
              + (f", essais concernés : {', '.join(hit)}" if hit else ""))
    print("   Les données de ces essais sont incomplètes : mieux vaut les retirer avant le fenêtrage, ou réenregistrer")


def main():
    subject = sys.argv[1] if len(sys.argv) > 1 else "test"
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        print("Recherche du flux EEG ...")
        eeg_inlet = StreamInlet(find_stream(
            "EEG", "   Flux EnobioEEG introuvable : lancez d'abord python acquisition/enobio_to_lsl.py "
                   "(sans casque, fake_nic.py avant)",
            name="EnobioEEG"))
        eeg_inlet.open_stream()   # commence immédiatement à mettre l'EEG en mémoire tampon
        print("Recherche du flux de triggers (lancez le programme de stimulation) ...")
        mk_inlet = StreamInlet(find_stream(
            "Markers", "   En attente du flux de triggers : lancez SSVEP_offline_acquire.py (Ctrl+C pour quitter)",
            name="SSVEP_trigger"))   # recherche par nom : quand LSL est activé dans NIC2, il existe aussi un flux "<nom>-Markers"
        mk_inlet.open_stream()
    except KeyboardInterrupt:
        print("Annulé, aucune donnée enregistrée")
        return

    info = eeg_inlet.info()
    fs = info.nominal_srate()
    n_ch = info.channel_count()
    ch_names = []
    ch = info.desc().child("channels").child("channel")
    for _ in range(n_ch):
        ch_names.append(ch.child_value("label") or f"EEG{len(ch_names)+1}")
        ch = ch.next_sibling()
    print(f"✅ EEG : {n_ch} canaux {ch_names}, {fs} Hz, enregistrement démarré (Ctrl+C pour arrêter plus tôt)")

    eeg_chunks, eeg_ts = [], []
    codes, mk_ts = [], []

    t_last_eeg = time.monotonic()
    no_eeg = False

    try:
        while True:
            data, ts = eeg_inlet.pull_chunk(timeout=0.1)
            if ts:
                if no_eeg:
                    gap = ts[0] - eeg_ts[-1] if eeg_ts else time.monotonic() - t_last_eeg
                    print(f"✅ EEG rétabli (interruption d'environ {gap:.1f} s)")
                    no_eeg = False
                eeg_chunks.append(np.asarray(data))
                eeg_ts.extend(ts)
                t_last_eeg = time.monotonic()
            elif not no_eeg and time.monotonic() - t_last_eeg > NO_EEG_WARN_SEC:
                print(f"!!!!!! Attention : aucun EEG reçu depuis {NO_EEG_WARN_SEC:.0f} s ! Vérifiez la fenêtre "
                      "d'enobio_to_lsl.py (NIC arrêté ? Bluetooth coupé ?)"
                      ", les essais pendant la coupure n'auront pas de données EEG")
                no_eeg = True

            sample, t = mk_inlet.pull_sample(timeout=0.0)
            while sample is not None:
                codes.append(int(sample[0]))
                mk_ts.append(t)
                print(f"trigger {sample[0]} @ {t:.3f}")
                if sample[0] == END_CODE:
                    raise KeyboardInterrupt
                sample, t = mk_inlet.pull_sample(timeout=0.0)
    except KeyboardInterrupt:
        pass

    # récupérer aussi l'EEG restant
    data, ts = eeg_inlet.pull_chunk(timeout=0.5)
    if ts:
        eeg_chunks.append(np.asarray(data))
        eeg_ts.extend(ts)

    if not eeg_chunks:
        print("Aucune donnée EEG reçue, rien n'est sauvegardé. Vérifiez qu'enobio_to_lsl.py publie bien les données")
        return
    report_gaps(eeg_ts, fs, codes, mk_ts)
    out_file = free_name(raw_dir, subject)
    if out_file.name != f"session_{subject}.npz":
        print(f"Remarque : session_{subject}.npz existe déjà, il n'est pas écrasé ; sauvegarde sous {out_file.name}")
    eeg = np.concatenate(eeg_chunks).T
    np.savez(out_file, eeg=eeg, eeg_ts=np.asarray(eeg_ts),
             marker_codes=np.asarray(codes), marker_ts=np.asarray(mk_ts),
             fs=fs, ch_names=np.asarray(ch_names))
    print(f"✅ Sauvegardé dans {out_file} : EEG {eeg.shape}, {len(codes)} triggers")


if __name__ == "__main__":
    main()
