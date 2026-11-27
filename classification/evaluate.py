"""
Évaluation du modèle + expérience de robustesse au bruit (étudiant 4)

Étapes : charger le modèle → entrer X_test → obtenir les prédictions → comparer aux vraies étiquettes
         → produire les métriques
La CCA est évaluée en parallèle sur le même jeu de test, et la précision est mesurée à différents
niveaux de bruit gaussien.

Utilisation (depuis la racine du projet, après classification/train.py) :
    python classification/evaluate.py
    python classification/evaluate.py --model data/models/cnn_ssvep.pt

Sorties (dossier results/) :
    confusion_cnn.png / confusion_cca.png   matrices de confusion sur le jeu de test propre
    confusion_cnn_high.png                  matrice de confusion du CNN avec bruit élevé
    noise_robustness.png                    courbes de précision en fonction du bruit
    evaluation_report.md                    rapport de comparaison (tableaux)
    evaluation_metrics.json                 toutes les valeurs
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
sys.path.insert(0, str(REPO / "classification"))

import config                                   # noqa: E402
from dataset import split_by_trial              # noqa: E402
from preprocessing import preprocess_dataset    # noqa: E402
from cca import CCAClassifier, confusion_matrix  # noqa: E402
from model import SSVEPNet, normalize           # noqa: E402

# Niveaux de bruit : écart-type du bruit = coefficient × écart-type du signal de la fenêtre
NOISE_LEVELS = {"clean": 0.0, "low": 0.5, "medium": 1.0, "high": 2.0, "very high": 4.0}
N_REPEATS = 3   # répétitions par niveau de bruit (bruits aléatoires différents), moyennées


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(REPO / "data" / "models" / "cnn_ssvep.pt"))
    p.add_argument("--data", default=None, help="par défaut, le fichier de données enregistré lors de l'entraînement")
    return p.parse_args()


# ------------------------------------------------------------
# Métriques
# ------------------------------------------------------------

def metrics(y_true, y_pred, n_classes):
    """Accuracy, Precision / Recall / F1 par classe, et leurs moyennes macro"""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(n_classes), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(n_classes), where=cm.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(n_classes), where=(precision + recall) > 0)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "per_class": {
            f"{f}Hz": {"precision": float(p), "recall": float(r), "f1": float(s)}
            for f, p, r, s in zip(config.FREQS, precision, recall, f1)
        },
        "confusion": cm.tolist(),
    }


def plot_confusion(cm, title, path):
    cm = np.asarray(cm)
    labels = [f"{f} Hz" for f in config.FREQS]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Real")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------
# Prédiction
# ------------------------------------------------------------

def predict_cnn(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(normalize(X)))
    return logits.argmax(1).numpy()


def add_noise(X, factor, rng):
    """Ajoute un bruit gaussien puis refait le prétraitement (simule le bruit large bande d'une acquisition réelle)"""
    if factor == 0:
        return X
    std = X.std(axis=-1, keepdims=True)
    noisy = X + factor * std * rng.standard_normal(X.shape)
    return preprocess_dataset(noisy, fs=config.FS)


def rel(path):
    """Chemin affiché dans le rapport, relatif à la racine du projet"""
    try:
        return Path(path).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def source_text(source):
    """Origine des données dans le rapport : nom du fichier d'origine + simulé / réel"""
    if not source:
        return "non enregistrée (ancien fichier de données ; relancer simulation/preprocess.py pour l'enregistrer)"
    kind = "données simulées" if "simulated" in source.replace("\\", "/").split("/") else "données réelles enregistrées"
    return f"{source} ({kind})"


def main():
    args = parse_args()

    # ---------- 1. Chargement du modèle ----------
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    model = SSVEPNet(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    print(f"Modèle chargé : {args.model} (epoch {ckpt['best_epoch']})")

    # ---------- 2. Récupération exacte du jeu de test utilisé à l'entraînement ----------
    data_path = args.data or ckpt["data_path"]
    d = np.load(data_path)
    X = d["data"] if "data" in d else d["X"]
    y = d["label"] if "label" in d else d["y"]
    trial_id = d["trial_id"]
    source = str(d["source"]) if "source" in d else None
    print(f"Origine des données : {source_text(source)}")
    if source and ckpt.get("source") and source != ckpt["source"]:
        print(f"⚠ L'origine des données diffère de l'entraînement ({ckpt['source']}) : "
              "le modèle n'a peut-être pas été entraîné sur ces données")
    _, _, _, Xte, yte, tte = split_by_trial(X, y, trial_id, ckpt["test_ratio"], seed=ckpt["seed"])
    if sorted(np.unique(tte).tolist()) != sorted(ckpt["test_trials"]):
        print("⚠ Le jeu de test diffère de celui enregistré à l'entraînement : vérifiez que le fichier de données n'a pas changé")
    print(f"Jeu de test : {len(Xte)} fenêtres, {len(np.unique(tte))} essais")

    n_classes = len(config.FREQS)
    cca = CCAClassifier()
    results = REPO / "results"
    results.mkdir(exist_ok=True)

    # ---------- 3. Métriques sur le jeu de test propre ----------
    clean = {
        "CNN": metrics(yte, predict_cnn(model, Xte), n_classes),
        "CCA": metrics(yte, cca.predict(Xte), n_classes),
    }
    plot_confusion(clean["CNN"]["confusion"], "1D-CNN (clean test set)", results / "confusion_cnn.png")
    plot_confusion(clean["CCA"]["confusion"], "CCA (clean test set)", results / "confusion_cca.png")

    # ---------- 4. Expérience de robustesse au bruit ----------
    rng = np.random.default_rng(123)
    noise = {name: {"CNN": [], "CCA": []} for name in NOISE_LEVELS}
    high_cm = np.zeros((n_classes, n_classes), dtype=int)
    for name, factor in NOISE_LEVELS.items():
        repeats = 1 if factor == 0 else N_REPEATS
        for _ in range(repeats):
            Xn = add_noise(Xte, factor, rng)
            p_cnn = predict_cnn(model, Xn)
            noise[name]["CNN"].append(float((p_cnn == yte).mean()))
            noise[name]["CCA"].append(float((cca.predict(Xn) == yte).mean()))
            if name == "high":
                high_cm += confusion_matrix(yte, p_cnn, n_classes)
        print(f"Bruit {name:9s} ({factor:.1f}×)  CNN {np.mean(noise[name]['CNN']):.3f}   "
              f"CCA {np.mean(noise[name]['CCA']):.3f}")
    plot_confusion(high_cm, "1D-CNN (high noise, 2.0x)", results / "confusion_cnn_high.png")

    # courbe de précision en fonction du bruit
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = list(NOISE_LEVELS.values())
    for name, marker in (("CNN", "o"), ("CCA", "s")):
        ys = [np.mean(noise[k][name]) for k in NOISE_LEVELS]
        ax.plot(xs, ys, marker=marker, label=name)
    ax.axhline(1 / n_classes, color="gray", ls=":", label="chance (25%)")
    ax.set_xticks(xs, [f"{k}\n{v:g}x" for k, v in NOISE_LEVELS.items()])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Noise robustness (2 s windows)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(results / "noise_robustness.png", dpi=120)
    plt.close(fig)

    # ---------- 5. Sauvegarde des valeurs et du rapport ----------
    summary = {"clean": clean, "noise": {k: {m: float(np.mean(v)) for m, v in d_.items()}
                                         for k, d_ in noise.items()},
               "noise_levels": NOISE_LEVELS, "model": args.model, "data": str(data_path),
               "source": source,
               "n_test_windows": int(len(Xte)), "n_test_trials": int(len(np.unique(tte)))}
    with open(results / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    lines = [
        "# Rapport d'évaluation du modèle et de robustesse au bruit",
        "",
        f"- Données : `{rel(data_path)}`",
        f"- Origine des données : {source_text(source)}",
        f"- Jeu de test : {len(Xte)} fenêtres de 2 s issues de {len(np.unique(tte))} essais "
        "(séparation par essai, sans recouvrement avec l'entraînement)",
        f"- Modèle CNN : `{rel(args.model)}` (epoch {ckpt['best_epoch']}, "
        f"augmentation à l'entraînement : {'oui' if ckpt['augment'] else 'non'})",
        "",
        "## 1. Jeu de test propre",
        "",
        "| Méthode | Accuracy | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for m in ("CNN", "CCA"):
        r = clean[m]
        lines.append(f"| {m} | {r['accuracy']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    lines += ["", "### Métriques du CNN par classe", "", "| Fréquence | Precision | Recall | F1 |", "| :--- | ---: | ---: | ---: |"]
    for f, r in clean["CNN"]["per_class"].items():
        lines.append(f"| {f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |")
    lines += ["", "### Matrice de confusion du CNN (lignes = réel, colonnes = prédit)", "",
              "| Réel \\ Prédit | " + " | ".join(f"{f} Hz" for f in config.FREQS) + " |",
              "| :--- |" + " ---: |" * n_classes]
    for f, row in zip(config.FREQS, clean["CNN"]["confusion"]):
        lines.append(f"| **{f} Hz** | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "## 2. Sensibilité au bruit", "",
              "Écart-type du bruit = coefficient × écart-type du signal de chaque fenêtre, refiltrage après ajout du bruit ; "
              f"chaque niveau est répété {N_REPEATS} fois et moyenné.", "",
              "| Niveau de bruit | Coefficient | CNN Accuracy | CCA Accuracy |", "| :--- | ---: | ---: | ---: |"]
    for k, v in NOISE_LEVELS.items():
        lines.append(f"| {k} | {v:g}× | {summary['noise'][k]['CNN']:.3f} | {summary['noise'][k]['CCA']:.3f} |")
    lines += ["", "Figures : `confusion_cnn.png`, `confusion_cca.png`, `confusion_cnn_high.png`, "
              "`noise_robustness.png`, `training_curve.png`", ""]
    (results / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nJeu de test propre  CNN acc {clean['CNN']['accuracy']:.3f}  F1 {clean['CNN']['f1']:.3f}  |  "
          f"CCA acc {clean['CCA']['accuracy']:.3f}  F1 {clean['CCA']['f1']:.3f}")
    print(f"✅ Rapport et figures sauvegardés dans {results}")


if __name__ == "__main__":
    main()
