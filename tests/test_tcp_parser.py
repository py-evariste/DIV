"""
Test 1 — Décodage du flux TCP de NIC (sans casque, sans pylsl)

Ce qui est testé :
    - NicParser recolle correctement des morceaux d'octets de longueur quelconque (lecture volontaire par
      blocs de 7 octets, qui coupent les échantillons au milieu) ;
    - avec et sans colonne de markers (--with-markers) ;
    - conversion nV → µV et sous-échantillonnage 500 → 250 Hz (Decimator) ;
    - sélection des canaux par l'ordre de config.ENOBIO_LAYOUT (select_channels) ;
    - la CCA retrouve la fréquence simulée sur la dernière fenêtre de 2 s.

Déroulement : pour chaque cas (sans/avec markers) × chaque fréquence (10/12/15/18 Hz), lance
acquisition/fake_nic.py --tcp sur un port local, lit 4 s de données, puis vérifie le résultat.

Utilisation (depuis la racine du projet) :
    python tests/test_tcp_parser.py
Résultat attendu : 8 lignes « OK », environ 250 Hz en sortie, RMS de l'ordre de 15–20 µV, code de sortie 0.
"""

import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "acquisition"))
sys.path.insert(0, str(REPO / "preprocessing"))
import config                                                   # noqa: E402
from enobio_to_lsl import NicParser, select_channels, Decimator  # noqa: E402
from preprocessing import preprocess_eeg                         # noqa: E402
from cca import CCAClassifier                                    # noqa: E402

PORT = 12399          # port local du faux serveur NIC
DURATION = 4.2        # secondes lues pour chaque cas
AMP = 6.0             # amplitude du SSVEP simulé (µV)


def run_case(freq, markers, idx, clf):
    cmd = [sys.executable, str(REPO / "acquisition" / "fake_nic.py"), "--tcp", "--port", str(PORT),
           "--freq", str(freq), "--amp", str(AMP)]
    if markers:
        cmd.append("--with-markers")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):                      # attendre que le faux serveur écoute
            try:
                s = socket.create_connection(("127.0.0.1", PORT), timeout=2)
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("le faux serveur NIC ne répond pas")
        parser, dec = NicParser(config.ENOBIO_N_CHANNELS, markers), Decimator(config.ENOBIO_FS // config.FS)
        out, t0 = [], time.time()
        while time.time() - t0 < DURATION:
            x = parser.feed(s.recv(7))           # petits blocs : teste le recollage d'échantillons coupés
            if len(x):
                out.append(dec.feed(x[:, idx]))
        s.close()
    finally:
        proc.kill()
        proc.wait()

    y = np.vstack(out).T                         # (canaux, échantillons) en µV
    rate = y.shape[1] / DURATION
    k = clf.predict_one(preprocess_eeg(y)[:, -int(config.WINDOW_SEC * config.FS):])
    ok = config.FREQS[k] == freq and abs(rate - config.FS) < 0.1 * config.FS
    print(f"markers={markers!s:5} {freq} Hz : {y.shape[1]} échantillons (~{rate:.0f} Hz en sortie), "
          f"RMS {np.sqrt((y ** 2).mean()):.1f} µV, CCA → {config.FREQS[k]} Hz  {'OK' if ok else 'ÉCHEC'}")
    return ok


def main():
    idx = select_channels(config.ONLINE_CHANNELS, [], config.ENOBIO_N_CHANNELS)
    clf = CCAClassifier()
    results = [run_case(f, m, idx, clf) for m in (False, True) for f in config.FREQS]
    print(f"\n{sum(results)}/{len(results)} cas réussis")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
