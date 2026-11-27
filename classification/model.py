"""
Modèle de classification CNN 1D (étudiant 3)

Architecture selon la section 5 de docs/ssvep.md :
    entrée EEG (2 × 500)
    → Conv1D → BatchNorm → ReLU → Pooling
    → Conv1D → ReLU → Pooling
    → Global Pooling
    → Dense
    → sortie 4 classes (10 / 12 / 15 / 18 Hz)

Dépendances : pip install torch
"""

import numpy as np
import torch
import torch.nn as nn


class SSVEPNet(nn.Module):
    def __init__(self, n_channels=2, n_classes=4, n_filters1=16, n_filters2=32, dropout=0.3):
        super().__init__()

        # noyau de la première convolution : 25 échantillons = 0,1 s (à 250 Hz), environ une période à 10~18 Hz
        self.block1 = nn.Sequential(
            nn.Conv1d(n_channels, n_filters1, kernel_size=25, padding=12),
            nn.BatchNorm1d(n_filters1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # deuxième convolution : continue l'extraction de caractéristiques sur le signal sous-échantillonné
        self.block2 = nn.Sequential(
            nn.Conv1d(n_filters1, n_filters2, kernel_size=11, padding=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # pooling global : supprime la dimension temporelle, ne garde que la réponse moyenne de chaque filtre
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters2, n_classes)

    def forward(self, x):
        # x : (batch, canaux, échantillons)
        x = self.block1(x)
        x = self.block2(x)
        x = self.global_pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.fc(x)   # renvoie des logits ; la perte d'entropie croisée inclut le softmax


def normalize(X):
    """
    Normalisation z-score de chaque canal de chaque fenêtre séparément.
    L'amplitude varie beaucoup selon le sujet et le contact des électrodes ; après normalisation,
    le modèle ne s'intéresse qu'à la forme d'onde et à la fréquence.
    X : (N, canaux, échantillons)
    """
    X = np.asarray(X, dtype=np.float32)
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True) + 1e-6
    return (X - mean) / std


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # auto-test rapide : entrée (8, 2, 500), la sortie doit être (8, 4)
    net = SSVEPNet()
    out = net(torch.randn(8, 2, 500))
    print("Forme de la sortie :", tuple(out.shape))
    print("Nombre de paramètres :", count_parameters(net))
