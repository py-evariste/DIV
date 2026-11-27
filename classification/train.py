"""
Entraînement du CNN 1D (étudiant 3)

Étapes : lecture des données (X, y) → séparation Train / Validation / Test par essai
         → construction du CNN 1D → entraînement → suivi des pertes Train/Val → sauvegarde du meilleur modèle

Utilisation (depuis la racine du projet) :
    python classification/train.py
    python classification/train.py --data data/processed/processed_dataset.npz --epochs 150 --augment

Sorties :
    data/models/cnn_ssvep.pt        poids du modèle + informations de séparation (evaluate.py utilise le même jeu de test)
    results/training_curve.png      courbes de perte / précision
    results/training_history.json   valeurs à chaque epoch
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
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")   # enregistre seulement les images, sans ouvrir de fenêtre
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
sys.path.insert(0, str(REPO / "classification"))

import config                          # noqa: E402
from dataset import split_by_trial     # noqa: E402
from model import SSVEPNet, normalize, count_parameters   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(REPO / "data" / "processed" / "processed_dataset.npz"))
    p.add_argument("--out", default=str(REPO / "data" / "models" / "cnn_ssvep.pt"))
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15,
                   help="arrêt anticipé si la perte de validation ne baisse plus pendant ce nombre d'epochs")
    p.add_argument("--test-ratio", type=float, default=0.25)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--augment", action="store_true",
                   help="ajoute un bruit gaussien aléatoire pendant l'entraînement pour améliorer la robustesse au bruit")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_data(path):
    d = np.load(path)
    # compatible avec les deux formats : simulation/preprocess.py produit (data, label), preprocessing/dataset.py produit (X, y)
    X = d["data"] if "data" in d else d["X"]
    y = d["label"] if "label" in d else d["y"]
    trial_id = d["trial_id"]
    return X, y, trial_id


def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def run_epoch(model, X, y, loss_fn, optimizer=None, batch=32, augment=False, rng=None):
    """Entraîne (si optimizer n'est pas None) ou valide sur une epoch ; renvoie la perte moyenne et la précision"""
    training = optimizer is not None
    model.train(training)
    idx = rng.permutation(len(X)) if training else np.arange(len(X))
    total_loss, total_correct = 0.0, 0

    for s in range(0, len(X), batch):
        b = idx[s:s + batch]
        xb = X[b]
        if training and augment:
            # augmentation : bruit gaussien de 0 à 1 fois l'écart-type du signal (données normalisées, écart-type ≈ 1)
            scale = rng.uniform(0, 1.0, size=(len(b), 1, 1)).astype(np.float32)
            xb = normalize(xb + scale * rng.standard_normal(xb.shape).astype(np.float32))
        xb = torch.from_numpy(xb)
        yb = torch.from_numpy(y[b])

        with torch.set_grad_enabled(training):
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * len(b)
        total_correct += (logits.argmax(1) == yb).sum().item()

    return total_loss / len(X), total_correct / len(X)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    # ---------- 1. Lecture des données ----------
    X, y, trial_id = load_data(args.data)
    # origine des données (enregistrement brut) ; absente des anciens fichiers
    with np.load(args.data) as d:
        source = str(d["source"]) if "source" in d else None
    print(f"Données : X {X.shape}, {len(np.unique(trial_id))} essais, fenêtres par classe {np.bincount(y).tolist()}")

    # ---------- 2. Séparation Train / Val / Test par essai ----------
    # les fenêtres d'un même essai se recouvrent fortement : elles doivent toutes aller du même côté,
    # sinon la précision est artificiellement gonflée
    Xtr, ytr, ttr, Xte, yte, tte = split_by_trial(X, y, trial_id, args.test_ratio, seed=args.seed)
    Xtr, ytr, ttr, Xva, yva, tva = split_by_trial(Xtr, ytr, ttr, args.val_ratio, seed=args.seed + 1)
    print(f"Train {len(Xtr)} fenêtres / {len(np.unique(ttr))} essais, "
          f"Val {len(Xva)} / {len(np.unique(tva))}, Test {len(Xte)} / {len(np.unique(tte))}")

    Xtr, Xva = normalize(Xtr), normalize(Xva)
    ytr, yva = ytr.astype(np.int64), yva.astype(np.int64)

    # ---------- 3. Construction du CNN 1D ----------
    model = SSVEPNet(n_channels=X.shape[1], n_classes=len(config.FREQS))
    print(f"Nombre de paramètres du modèle : {count_parameters(model)}")
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # ---------- 4. Entraînement, suivi des pertes Train / Val ----------
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val, best_state, best_epoch, wait = np.inf, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, Xtr, ytr, loss_fn, optimizer, args.batch, args.augment, rng)
        va_loss, va_acc = run_epoch(model, Xva, yva, loss_fn, None, args.batch, rng=rng)
        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)

        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  |  "
                  f"val loss {va_loss:.3f} acc {va_acc:.3f}")

        # arrêt anticipé : on garde le modèle à la plus faible perte de validation
        if va_loss < best_val - 1e-4:
            best_val, best_epoch, wait = va_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"La perte de validation n'a pas baissé depuis {args.patience} epochs : arrêt à l'epoch {epoch}")
                break

    # ---------- 5. Sauvegarde du modèle ----------
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "model_args": {"n_channels": int(X.shape[1]), "n_classes": len(config.FREQS)},
        "freqs": config.FREQS,
        "data_path": str(args.data),
        "source": source,
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "test_trials": np.unique(tte).tolist(),
        "best_epoch": best_epoch,
        "augment": args.augment,
    }, out)
    print(f"✅ Meilleur modèle sauvegardé (epoch {best_epoch}, val loss {best_val:.3f}) : {out}")

    # ---------- 6. Courbes de perte / précision ----------
    results = REPO / "results"
    results.mkdir(exist_ok=True)
    with open(results / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Validation")
    ax1.axvline(best_epoch, color="gray", ls=":", label=f"best epoch {best_epoch}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Validation")
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Accuracy"); ax2.legend()
    plt.tight_layout()
    plt.savefig(results / "training_curve.png", dpi=120)
    print(f"✅ Courbes d'entraînement : {results / 'training_curve.png'}")


if __name__ == "__main__":
    main()
