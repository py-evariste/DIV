"""
Test 2 — Contrôle de la souris en ligne sur un flux NIC2 simulé (nécessite pylsl)

Ce qui est testé, de bout en bout, avec les vrais scripts :
    acquisition/fake_nic.py (flux LSL "NIC-EEG", 8 canaux, 500 Hz, en nV, noms de canaux)
    → control/mouse_control.py --dry-run (lecture LSL, détection de l'unité, sélection des 6 canaux
      par leur nom, 500 → 250 Hz, prétraitement, CCA, seuil automatique, 2 confirmations)

Pour chaque fréquence (10/12/15/18 Hz) puis sans regarder de carré (0), on lance le simulateur, on fait tourner
mouse_control.py pendant DURATION secondes et on lit le nombre de déplacements par direction qu'il affiche
à la fin. --dry-run : la souris réelle ne bouge pas.

Critères de réussite :
    - en fixant un carré : au moins MIN_MOVES déplacements dans la bonne direction et aucun dans une autre ;
    - sans regarder de carré : aucun déplacement.

Utilisation (depuis la racine du projet) :
    python tests/test_online_control.py            # signal faible par défaut (SSVEP 3 µV, bruit 8 µV)
    python tests/test_online_control.py --amp 6    # signal plus fort
    python tests/test_online_control.py --no-labels   # flux sans noms de canaux (recherche par ordre)
Résultat attendu : 5 lignes « OK » et code de sortie 0 (environ 1 min 30).
Remarque : un autre flux "NIC-EEG" (le vrai NIC2) ne doit pas tourner en même temps.
"""

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
import config   # noqa: E402

MIN_MOVES = 10


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--amp", type=float, default=3.0, help="amplitude du SSVEP simulé (µV)")
    p.add_argument("--duration", type=float, default=15.0, help="durée de chaque cas (s)")
    p.add_argument("--no-labels", action="store_true", help="flux simulé sans noms de canaux")
    return p.parse_args()


def run_case(freq, args):
    fake = [sys.executable, str(REPO / "acquisition" / "fake_nic.py"), "--freq", str(freq), "--amp", str(args.amp)]
    if args.no_labels:
        fake.append("--no-labels")
    sim = subprocess.Popen(fake, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2)   # laisser le flux LSL apparaître sur le réseau local
        ctl = subprocess.run(
            [sys.executable, str(REPO / "control" / "mouse_control.py"), "--dry-run",
             "--duration", str(args.duration)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=args.duration + 60)
    finally:
        sim.kill()
        sim.wait()

    out = ctl.stdout
    counts = {d: int(n) for d, n in re.findall(r"(right|left|up|down)=(\d+)", out.splitlines()[-1] if out else "")}
    chans = next((l.strip() for l in out.splitlines() if "Canaux utilisés" in l), "?")
    if freq:
        want = config.FREQ_TO_DIRECTION[freq]
        others = sum(n for d, n in counts.items() if d != want)
        ok = counts.get(want, 0) >= MIN_MOVES and others == 0
        label = f"{freq} Hz (attendu : {want})"
    else:
        ok = bool(counts) and sum(counts.values()) == 0
        label = "aucun carré (attendu : immobile)"
    print(f"{label:30s} {counts}  {'OK' if ok else 'ÉCHEC'}")
    return ok, chans


def main():
    args = parse_args()
    print(f"SSVEP simulé {args.amp} µV, {args.duration:g} s par cas"
          + (", flux sans noms de canaux" if args.no_labels else ""))
    results = []
    for freq in config.FREQS + [0]:
        ok, chans = run_case(freq, args)
        results.append(ok)
    print(f"({chans})")
    print(f"\n{sum(results)}/{len(results)} cas réussis")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
