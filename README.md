# IA_projet_NIC — Contrôle de la souris sans contact par SSVEP (version Enobio)

Interface cerveau-machine SSVEP : 4 carrés clignotent à l'écran à 10/12/15/18 Hz ; la souris se déplace
dans la direction du carré que l'on fixe du regard
(10 Hz droite, 12 Hz haut, 15 Hz bas, 18 Hz gauche, voir `preprocessing/config.py`).

Matériel d'acquisition : **Neuroelectrics Enobio 8** + **NIC2 2.1.4.4** (données lues via le flux LSL de NIC2).
Ce projet est porté depuis `ssvep-mouse-bci` (qui utilisait jwmke/eeg + Pico W) : seule la couche
d'acquisition a changé ; le prétraitement, la CCA, le CNN et les programmes de stimulation sont inchangés.
Toute la partie ordinateur tourne sous Windows.

Documentation de référence dans `ref/` : `NIC-User-Manual-1_4_6.pdf` (p. 44-45 TCP, p. 46-49 LSL,
p. 50 format de fichier .easy) et `NIC_QuickStart_Guide.pdf`, tous deux pour l'ancien NIC 1.x.
Pour NIC2, voir le manuel NIC2 2.1.2 (p. 21–22 Protocol Settings, p. 43 Data streaming, p. 59 formats de fichier).

## Flux de données

```
Enobio ─Bluetooth─→ NIC2 (Protocol Settings : LSL activé, outlet « NIC ») ─LSL "NIC-EEG" (500 Hz)─┐
   ├→ control/mouse_control.py (6 canaux occipitaux, nV→µV, 500→250 Hz, CCA) ─→ déplace la souris Windows
   └→ acquisition/enobio_to_lsl.py (même conversion) ─LSL "EnobioEEG" (250 Hz, µV)─→
          ├→ record_session.py ─→ data/raw/session_xx.npz
          └→ live_view.py (signal en temps réel + spectre)
   stimulus/SSVEP_offline_acquire.py ─LSL trigger "SSVEP_trigger"─┘
   data/raw → preprocessing/ (filtrage, fenêtrage, CCA) → classification/ (CNN 1D)
```

## Arborescence

```
acquisition/
  enobio_to_lsl.py     lit NIC-EEG de NIC2 (ou, avec --tcp, le serveur TCP de l'ancien NIC) → flux LSL "EnobioEEG" (6 canaux occipitaux, µV, 250 Hz)
  fake_nic.py          simule NIC2 : émet un faux flux NIC-EEG (--freq choisit la fréquence fixée ; --tcp simule le TCP de l'ancien NIC)
  record_session.py    enregistre EnobioEEG et SSVEP_trigger ensemble → data/raw/session_<numéro>.npz (n'écrase jamais un fichier existant)
  live_view.py         signal en temps réel + densité spectrale de puissance
stimulus/              interface de stimulation PsychoPy (SSVEP.py pour le débogage ; SSVEP_online.py pour le contrôle en ligne, avec le pointeur visible ;
                       SSVEP_offline_acquire.py protocole d'acquisition hors ligne, 40 essais)
control/
  mouse_control.py     contrôle en ligne : EEG temps réel → CCA → déplacement de la souris Windows (--calibrate / --dry-run)
preprocessing/
  config.py            paramètres communs : 250 Hz, fenêtres, filtrage + paramètres Enobio (nom de l'outlet LSL, disposition des électrodes ENOBIO_LAYOUT, canaux utilisés en ligne)
  preprocessing.py     suppression de tendance + passe-bande 6–45 Hz + coupe-bande 50 Hz
  dataset.py           découpe les essais selon les triggers → (N, 2, 500)
  cca.py               classifieur CCA sans entraînement
simulation/            données simulées, au même format que les enregistrements réels
classification/        CNN 1D (PyTorch) : model.py, train.py, evaluate.py
tests/                 tests sans casque : décodage TCP, contrôle en ligne de bout en bout, chaîne hors ligne (voir « Tests »)
docs/ssvep.md          planning sur trois mois du projet d'origine (pour le matériel, ce README fait foi)
```

## Réglages NIC2 (2.1.4.4)

**Avec LSL (par défaut, recommandé)**
1. NIC2 → Protocol Settings → Data streaming : activer **LSL** (désactivé par défaut depuis la 2.1), nom de l'outlet : **`NIC`**.
2. NIC2 crée quatre flux : `NIC-EEG`, `NIC-Markers`, `NIC-Accelerometer`, `NIC-Quality` ; le programme lit `NIC-EEG` par défaut.
   Si vous avez choisi un autre nom d'outlet, ajoutez `--from-lsl <nom>`.
3. L'unité est lue dans la description du flux ; si elle n'est pas indiquée, elle est déduite de l'ordre de grandeur des valeurs (nV/µV), et le programme affiche le résultat.
4. Le flux `NIC-Markers` de NIC2 ne peut pas être confondu avec `SSVEP_trigger` du programme de stimulation : l'enregistrement cherche le flux de triggers par son nom.
5. Nécessite `pip install pylsl`.

**TCP (solution de secours, déconseillée)** : dans NIC2 2.1.4.4, le TCP exige un « certificat serveur + clé API » ;
sans configuration, NIC2 affiche « TCP server could not be started ». Le programme propose une option expérimentale
`--tcp --tls --cafile <certificat> --api-key <CLÉ>`, mais NIC2 ne documente pas le format d'authentification de la clé API :
la connexion n'est pas garantie. Pour l'ancien NIC 1.x et `fake_nic.py --tcp`, un simple `--tcp` suffit.

Il est conseillé d'activer le filtre secteur 50 Hz (line noise filter) dans My Devices ; le programme applique aussi un coupe-bande à 50 Hz.

## Électrodes

1. Chaque canal de l'Enobio est « électrode − référence », la référence étant CMS/DRL ; aucun calcul bipolaire n'est nécessaire.
2. Protocole NIC2 **SSVEP_Mouse** : les 6 électrodes utilisables avec du gel sont toutes placées en région occipitale / pariéto-occipitale
   (là où le SSVEP est le plus fort). Les canaux 1 à 6 sont, dans l'ordre (les ch7 et ch8 de l'Enobio 8 ne sont pas utilisés ;
   CMS/DRL sur Sticktrodes collées sur les mastoïdes) :

   | ch1 | ch2 | ch3 | ch4 | ch5 | ch6 |
   | --- | --- | --- | --- | --- | --- |
   | O1 | Oz | O2 | PO3 | Pz | PO4 |

   Cet ordre est défini par `ENOBIO_LAYOUT` dans `preprocessing/config.py`. Le programme cherche d'abord les électrodes
   par les noms de canaux du flux LSL de NIC2, et n'utilise cet ordre que si le flux ne contient pas de noms ; au démarrage,
   il affiche « Canaux utilisés : O1=ch1 ... (par les noms de canaux NIC2 / dans l'ordre de config.ENOBIO_LAYOUT) », à vérifier.
3. La CCA en ligne utilise par défaut les 6 canaux (`ONLINE_CHANNELS`) ; on peut n'en utiliser qu'une partie avec `--use O1,Oz,O2`.
   Le jeu de données hors ligne et le CNN utilisent toujours `CH_NAMES` (O1, O2) ; les 6 canaux sont enregistrés.

## Contrôle de la souris en ligne

`control/mouse_control.py` prend toutes les 0,25 s les 2 dernières secondes d'EEG, les prétraite et applique la CCA (sans entraînement).
La souris ne se déplace dans la direction correspondante que si le coefficient de corrélation maximal dépasse le seuil,
dépasse le deuxième d'une certaine marge, et si deux décisions consécutives concordent.
Quand on ne regarde aucun carré, la souris ne bouge pas. La souris est déplacée via user32 de Windows, sans bibliothèque supplémentaire.

```
# 1. NIC2 connecté à l'Enobio, LSL activé (outlet « NIC »), streaming démarré
#    Sans casque : python acquisition/fake_nic.py --freq 12 --amp 6
# 2. Interface de stimulation (pointeur de souris visible)
& "c:\Program Files\PsychoPy\python.exe" stimulus/SSVEP_online.py
# 3. Calibrer d'abord le seuil : 30 s sans regarder les carrés, puis 30 s sur chaque carré ; noter la corrélation maximale
python control/mouse_control.py --calibrate
# 4. Afficher seulement les décisions, sans bouger la souris (0.5 n'est qu'un exemple : utilisez votre valeur calibrée)
python control/mouse_control.py --dry-run --threshold 0.5
# 5. Contrôle réel
python control/mouse_control.py --threshold 0.5
```

Valeurs par défaut dans `ONLINE_*` de `config.py` : seuil fixé automatiquement selon le nombre de canaux
(0,30 + 0,02 × nombre de canaux, soit 0,42 pour 6 canaux et 0,46 pour 8), marge 0,05, 2 décisions consécutives, 25 pixels par pas.
Plus il y a de canaux, plus la corrélation « au repos » (sans regarder de carré) est élevée, d'où un seuil plus haut.
Le seuil dépend de chaque personne : faites toujours `--calibrate` d'abord et prenez une valeur entre « le maximum au repos »
et « la valeur en fixant un carré ».
Pour enregistrer ou utiliser live_view en même temps : lancer d'abord `enobio_to_lsl.py`, puis `mouse_control.py --source bridge`.

## Tests

Les scripts de `tests/` tournent **sans casque** : `acquisition/fake_nic.py` remplace NIC2 et l'Enobio par un EEG
simulé. Ils vérifient la **logique du programme** (format des données, conversion d'unités, sélection des canaux,
CCA, décision de la souris), **pas la qualité de détection sur un vrai EEG**. Lancer depuis la racine du projet ;
code de sortie 0 = réussi.

| Commande | Ce qui est vérifié |
| --- | --- |
| `python tests/test_tcp_parser.py` | décodage du flux TCP de NIC (avec et sans colonne de markers), nV→µV, 500→250 Hz |
| `python tests/test_online_control.py` | flux LSL `NIC-EEG` simulé → `mouse_control.py --dry-run` : bonne direction pour chaque fréquence, souris immobile au repos (nécessite pylsl ; arrêter le vrai NIC2 pendant le test) |
| `python tests/test_offline_pipeline.py` | simulation de 40 essais → prétraitement et fenêtrage → CCA |

Avec l'Enobio, vérifier ensuite le signal réel : `live_view.py` (pic à la fréquence du carré fixé), puis
`mouse_control.py --calibrate` et `--dry-run` avant le contrôle réel.
## Acquisition hors ligne et entraînement

Dépendances : `pip install numpy scipy matplotlib pylsl torch` ; le programme de stimulation utilise PsychoPy.

```
python acquisition/enobio_to_lsl.py           # lit NIC-EEG ; affiche toutes les 5 s la fréquence d'échantillonnage et le RMS de O1/O2
python acquisition/live_view.py               # vérifier d'abord le signal : un pic doit apparaître dans le spectre en fixant un carré
python acquisition/record_session.py s01
& "c:\Program Files\PsychoPy\python.exe" stimulus/SSVEP_offline_acquire.py
python simulation/preprocess.py data/raw/session_s01.npz
python preprocessing/cca.py data/processed/processed_dataset.npz
python classification/train.py --augment
python classification/evaluate.py
```
Sans casque, remplacer la première étape par `python acquisition/fake_nic.py --follow-markers` + `python acquisition/enobio_to_lsl.py`.

Validation en simulation (sans LSL) :
```
python simulation/simulate_EEG.py
python simulation/preprocess.py
python preprocessing/cca.py data/processed/processed_dataset.npz
python classification/train.py --augment
python classification/evaluate.py
```
