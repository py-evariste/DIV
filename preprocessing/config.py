# ============================================================
# Paramètres communs du projet
# Tous les scripts lisent leurs paramètres ici : pour changer un paramètre, on ne modifie que ce fichier
# ============================================================

# Fréquence d'échantillonnage
# L'Enobio échantillonne à 500 Hz ; enobio_to_lsl.py moyenne deux points pour descendre à 250 Hz,
# ainsi une fenêtre de 2 s fait toujours 500 points et le prétraitement, la CCA et le CNN restent inchangés
FS = 250

# Canaux
# Canaux utilisés par le jeu de données hors ligne / le CNN (dataset.py les sélectionne par leur nom
# dans les fichiers enregistrés ; ce sont les canaux d'entrée du CNN)
# Les canaux utilisés par la CCA en ligne sont définis plus bas dans ONLINE_CHANNELS (les 6 par défaut)
CH_NAMES = ["O1", "O2"]

# Fréquences de stimulation (Hz), numéros de trigger et directions de la souris
# Les triggers 1 à 4 correspondent à ceux de SSVEP_offline_acquire.py
FREQS = [10, 12, 15, 18]
TRIGGER_TO_FREQ = {1: 10, 2: 12, 3: 15, 4: 18}
FREQ_TO_DIRECTION = {10: "right", 12: "up", 15: "down", 18: "left"}

# Durée de stimulation de chaque essai (secondes)
STIM_DURATION = 6

# Fenêtrage
WINDOW_SEC = 2.0     # longueur de fenêtre : 2 s → 500 échantillons
STEP_SEC = 0.5       # pas de glissement
SKIP_SEC = 0.5       # on retire les 0,5 premières secondes de chaque essai (latence de la réponse visuelle)

# Prétraitement
LOWCUT = 6
HIGHCUT = 45
NOTCH_FREQ = 50

# CCA
N_HARMONICS = 2      # fondamentale + 2e harmonique (18 Hz × 2 = 36 Hz, dans la bande passante 45 Hz)

# Contrôle de la souris en ligne (control/mouse_control.py)
# Le seuil doit être ajusté au signal réel de chaque personne : lancer d'abord mouse_control.py --calibrate
ONLINE_UPDATE_SEC = 0.25   # une décision toutes les 0,25 s (longueur de fenêtre : WINDOW_SEC ci-dessus)
# Coefficient de corrélation CCA maximal sous le seuil → on considère qu'aucun carré n'est regardé, la souris ne bouge pas.
# Plus il y a de canaux, plus la corrélation « au repos » est élevée (simulation : 2 canaux ≈ 0,2–0,26,
# 6 canaux ≈ 0,25–0,41, 8 canaux ≈ 0,3–0,45), donc le seuil par défaut dépend du nombre de canaux :
# 0,30 + 0,02 × nombre de canaux (2 canaux 0,34 ; 6 canaux 0,42 ; 8 canaux 0,46). Mettre un nombre pour fixer le seuil.
ONLINE_THRESHOLD = None
ONLINE_MARGIN = 0.05       # le premier doit dépasser le deuxième d'au moins cette marge
ONLINE_CONFIRM = 2         # 2 décisions identiques consécutives avant de bouger (évite les mouvements intempestifs)
ONLINE_SPEED_PX = 25       # pixels par déplacement (4 décisions par seconde → 100 pixels/s)


# ============================================================
# Matériel d'acquisition : Neuroelectrics Enobio 8 + NIC2 2.1.4.4
# Manuels : NIC2 2.1.2 p. 21-22, p. 43 (LSL/TCP) ; ancien NIC-User-Manual-1_4_6.pdf (ref/) p. 44-49
# ============================================================

# Source de données par défaut : le flux LSL de NIC2 lui-même, "<NIC2_LSL_OUTLET>-EEG"
# (NIC2 → Protocol Settings → activer LSL, nom de l'outlet « NIC » → crée NIC-EEG)
# Dans NIC2 2.1.4.4, le TCP exige un certificat + une clé API ; l'activer tel quel donne
# "TCP server could not be started", d'où le choix de LSL par défaut
NIC2_LSL_OUTLET = "NIC"

# Serveur TCP de NIC (solution de secours, utilisé seulement avec --tcp ; adresse et port affichés
# dans les réglages "TCP Server" de NIC). Si NIC et ce programme tournent sur le même PC : 127.0.0.1
NIC_HOST = "127.0.0.1"
NIC_PORT = 1234

# Nombre de canaux du modèle d'Enobio : Enobio 8 → 8, Enobio 20 → 20 (doit correspondre au réglage de NIC)
ENOBIO_N_CHANNELS = 8
ENOBIO_FS = 500              # l'Enobio est fixé à 500 Hz ; enobio_to_lsl.py rééchantillonne à FS ci-dessus

# Disposition des électrodes (montage)
# Chaque canal de l'Enobio est « électrode − référence » (référence CMS/DRL), aucun calcul bipolaire n'est nécessaire.
# Dans le protocole NIC2 "SSVEP_Mouse", les canaux 1 à 6 sont placés dans l'ordre aux positions ci-dessous
# (toutes en région occipitale / pariéto-occipitale, là où le SSVEP est le plus fort).
# Seules 6 électrodes peuvent recevoir du gel, donc les ch7 et ch8 de l'Enobio 8 ne sont pas utilisés
# (NIC2 envoie quand même 8 canaux ; le programme ignore les deux derniers).
# CMS/DRL sont des Sticktrodes collées sur les mastoïdes.
# Si le flux LSL de NIC2 contient les noms des canaux, le programme les cherche d'abord par leur nom ;
# sinon il utilise l'ordre ci-dessous. Si l'ordre des électrodes change dans NIC2, le modifier ici.
ENOBIO_LAYOUT = ["O1", "Oz", "O2", "PO3", "Pz", "PO4"]   # pas de trou POz sur le bonnet : Pz à la place (recherche par nom insensible à la casse, PZ convient aussi)

# Canaux utilisés par la CCA en ligne : plus il y a de canaux, plus le SSVEP est généralement stable
# (la CCA trouve automatiquement un poids pour chaque canal)
ONLINE_CHANNELS = list(ENOBIO_LAYOUT)
# Canaux relayés par enobio_to_lsl.py / enregistrés par record_session.py (on enregistre tout ;
# hors ligne, dataset.py sélectionne ensuite CH_NAMES)
BRIDGE_CHANNELS = list(ENOBIO_LAYOUT)
