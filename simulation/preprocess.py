import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]

# Utilise le code commun de prétraitement et de fenêtrage de preprocessing/, plutôt qu'une chaîne MNE séparée
sys.path.insert(0, str(REPO / "preprocessing"))
from dataset import build_dataset, source_name  # noqa: E402

# Entrée : données simulées, ou données réelles enregistrées par record_session.py
raw_file = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "simulated" / "sim_raw_eeg.npz"
out_file = REPO / "data" / "processed" / "processed_dataset.npz"
out_file.parent.mkdir(parents=True, exist_ok=True)

# Prétraitement (suppression de tendance + passe-bande 6~45 Hz + coupe-bande 50 Hz) → découpage des essais
# selon les triggers → fenêtres glissantes de 2 s
X, y, trial_id = build_dataset(raw_file)

# Sauvegarde du jeu de données prétraité (source indique le fichier d'origine : données simulées et réelles
# partagent le même fichier de sortie, c'est ce champ qui permet de les distinguer)
np.savez(out_file, data=X, label=y, trial_id=trial_id, source=source_name(raw_file))
print(f"✅ Prétraitement terminé, sortie : {out_file}")
print(f"Origine des données : {source_name(raw_file)}")
print(f"Forme du jeu de données X : {X.shape}, nombre d'essais : {len(np.unique(trial_id))}, "
      f"fenêtres par classe : {np.bincount(y).tolist()} (étiquettes 0~3 = 10/12/15/18 Hz)")
