"""
Test 3 — Chaîne hors ligne sur données simulées (sans casque, sans pylsl)

Ce qui est testé, avec les vrais scripts :
    simulation/simulate_EEG.py   génère data/simulated/sim_raw_eeg.npz (40 essais, même format que record_session.py)
    simulation/preprocess.py     prétraitement + découpage par triggers → data/processed/processed_dataset.npz
    preprocessing/cca.py         précision de la CCA sur toutes les fenêtres

Critères de réussite : 320 fenêtres (40 essais × 8 fenêtres de 2 s), 80 par classe, précision CCA ≥ 0,95.

Utilisation (depuis la racine du projet) :
    python tests/test_offline_pipeline.py
Résultat attendu : « Précision CCA : 1.000 (320 fenêtres de 2 s) », 3 lignes « OK », code de sortie 0.
Remarque : écrase data/simulated/sim_raw_eeg.npz et data/processed/processed_dataset.npz (dossier data/ ignoré par git).
"""

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(script, *args):
    r = subprocess.run([sys.executable, str(REPO / script), *args], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout.strip())
    if r.returncode:
        print(r.stderr.strip())
        raise SystemExit(f"ÉCHEC : {script} a renvoyé {r.returncode}")
    return r.stdout


def main():
    run("simulation/simulate_EEG.py")
    out = run("simulation/preprocess.py")
    shape_ok = "(320, 2, 500)" in out and "[80, 80, 80, 80]" in out
    print(f"Forme du jeu de données et équilibre des classes : {'OK' if shape_ok else 'ÉCHEC'}")

    out = run("preprocessing/cca.py", "data/processed/processed_dataset.npz")
    m = re.search(r"Précision CCA : ([0-9.]+)", out)
    acc = float(m.group(1)) if m else 0.0
    acc_ok = acc >= 0.95
    print(f"Précision CCA {acc:.3f} ≥ 0,95 : {'OK' if acc_ok else 'ÉCHEC'}")

    sys.exit(0 if shape_ok and acc_ok else 1)


if __name__ == "__main__":
    main()
