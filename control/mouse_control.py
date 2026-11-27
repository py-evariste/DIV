"""
Contrôle de la souris SSVEP en ligne : EEG en temps réel → CCA sur les 2 dernières secondes toutes les 0,25 s
→ déplacement de la souris Windows

La souris se déplace dans la direction du carré clignotant que l'on fixe (voir config.FREQ_TO_DIRECTION) :
    10 Hz → droite    12 Hz → haut    15 Hz → bas    18 Hz → gauche
Si aucun carré n'est regardé (corrélation maximale sous le seuil, ou pas assez d'écart avec le deuxième),
la souris ne bouge pas. Pour éviter les mouvements intempestifs, il faut --confirm décisions consécutives
dans la même direction avant de bouger.

Sources de données :
    par défaut       lit directement le flux LSL de NIC2 "NIC-EEG" (NIC2 → Protocol Settings → activer LSL,
                     nom de l'outlet « NIC »)
    --from-lsl X     si l'outlet NIC2 ne s'appelle pas NIC : lit "X-EEG"
    --tcp            lit le serveur TCP de l'ancien NIC (dans NIC2 2.1.4.4 le TCP exige certificat + clé API,
                     voir --tls/--api-key, expérimental)
    --source bridge  lit "EnobioEEG" relayé par enobio_to_lsl.py (quand on enregistre en même temps)
    Nécessite pip install pylsl (sauf en mode --tcp)

Utilisation :
    1. NIC2 connecté à l'Enobio, streaming démarré (sans casque : python acquisition/fake_nic.py --freq 12 --amp 6)
    2. Ouvrir l'interface de stimulation : & "c:\\Program Files\\PsychoPy\\python.exe" stimulus/SSVEP_online.py
    3. python control/mouse_control.py --calibrate   # regarder d'abord les corrélations pour choisir le seuil
       python control/mouse_control.py --dry-run     # affiche seulement les décisions, sans bouger la souris
       python control/mouse_control.py               # contrôle réel de la souris
    Ctrl+C pour arrêter.
Réglages :
    --threshold  la corrélation maximale doit le dépasser pour compter comme « regarde un carré »
                 (défaut config.ONLINE_THRESHOLD)
    --margin     écart minimal entre le premier et le deuxième (défaut config.ONLINE_MARGIN)
    --confirm    nombre de décisions identiques consécutives avant de bouger (défaut config.ONLINE_CONFIRM)
    --speed      pixels par mise à jour (défaut config.ONLINE_SPEED_PX ; 4 mises à jour par seconde)
Conseil : commencer par --calibrate, noter la corrélation maximale typique sans regarder de carré, puis en
fixant un carré, et prendre un seuil entre les deux.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import argparse
import ctypes
import socket
import time
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
sys.path.insert(0, str(REPO / "acquisition"))
import config                                                     # noqa: E402
from cca import CCAClassifier                                      # noqa: E402
from preprocessing import preprocess_eeg                           # noqa: E402
from enobio_to_lsl import make_reader, add_source_args, select_channels, Decimator, LSL_NAME   # noqa: E402

DIR_VEC = {"right": (1, 0), "left": (-1, 0), "up": (0, -1), "down": (0, 1)}   # coordonnées écran : y vers le bas


# ---------------- Souris (user32 de Windows, aucune bibliothèque supplémentaire) ----------------
class Mouse:
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.user32 = ctypes.windll.user32 if hasattr(ctypes, "windll") else None
        if self.user32:
            # pour que les coordonnées soient en vrais pixels même avec une mise à l'échelle haute résolution (DPI)
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass
            self.w = self.user32.GetSystemMetrics(0)
            self.h = self.user32.GetSystemMetrics(1)

    def pos(self):
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
        p = POINT()
        self.user32.GetCursorPos(ctypes.byref(p))
        return p.x, p.y

    def move(self, dx, dy):
        if self.dry_run or self.user32 is None:
            return None
        x, y = self.pos()
        nx = min(max(x + dx, 0), self.w - 1)
        ny = min(max(y + dy, 0), self.h - 1)
        self.user32.SetCursorPos(int(nx), int(ny))
        return nx, ny


# ---------------- Sources EEG : renvoient toutes de nouveaux échantillons (n, len(channels)) en µV à config.FS ----------------
class LslSource:
    """Lit "EnobioEEG" relayé par enobio_to_lsl.py (250 Hz, µV, avec noms de canaux) et sélectionne channels par nom."""

    def __init__(self, name, channels):
        from pylsl import StreamInlet, resolve_byprop
        print(f"Recherche du flux LSL \"{name}\" (lancer d'abord acquisition/enobio_to_lsl.py) ...")
        while True:
            found = resolve_byprop("name", name, timeout=2)
            if found:
                break
            print("   Pas encore trouvé, on attend ...")
        self.inlet = StreamInlet(found[0], max_buflen=10)
        info = self.inlet.info()
        if int(info.nominal_srate()) != config.FS:
            raise SystemExit(f"Le flux est à {info.nominal_srate()} Hz, {config.FS} Hz attendus")
        self.n = info.channel_count()
        labels, ch = [], info.desc().child("channels").child("channel")
        for _ in range(self.n):
            labels.append(ch.child_value("label") or "")
            ch = ch.next_sibling()
        low = [l.lower() for l in labels]
        missing = [c for c in channels if c.lower() not in low]
        if missing:
            raise SystemExit(f"Canaux {missing} absents de {name} (il contient {labels})")
        self.idx = [low.index(c.lower()) for c in channels]
        print(f"✅ Connecté à {name}, canaux utilisés : {channels}")

    def read(self):
        data, _ = self.inlet.pull_chunk(timeout=0.05)
        return np.asarray(data, dtype=float).reshape(-1, self.n)[:, self.idx]


class NicSource:
    """Lit directement le flux LSL NIC-EEG de NIC2 (par défaut) ou le TCP (--tcp), et sélectionne channels par nom d'électrode."""

    def __init__(self, args, channels):
        self.reader, fs_in = make_reader(args)
        if fs_in % config.FS:
            raise SystemExit(f"La fréquence d'entrée {fs_in} Hz n'est pas un multiple entier de FS={config.FS}")
        self.dec = Decimator(fs_in // config.FS)
        n_ch = getattr(self.reader, "n_channels", args.channels)
        self.idx = select_channels(channels, getattr(self.reader, "labels", []), n_ch)
        self.n_out = len(channels)

    def read(self):
        x = self.reader.read()
        if len(x) == 0:
            return np.zeros((0, self.n_out))
        return self.dec.feed(x[:, self.idx])

# ---------------- Logique de décision (isolée pour faciliter les tests) ----------------
class Decider:
    """Scores CCA → direction (ou None). Ne renvoie une direction qu'après confirm décisions identiques consécutives."""

    def __init__(self, threshold, margin, confirm):
        self.clf = CCAClassifier()
        self.threshold, self.margin, self.confirm = threshold, margin, confirm
        self.history = deque(maxlen=confirm)

    def step(self, window):
        """window : données brutes (canaux, n) en µV → (scores, fréquence décidée ou None, direction confirmée ou None)"""
        eeg = preprocess_eeg(window)
        sc = self.clf.scores(eeg)
        order = np.argsort(sc)[::-1]
        best, second = sc[order[0]], sc[order[1]]
        freq = config.FREQS[order[0]] if (best >= self.threshold and best - second >= self.margin) else None
        self.history.append(freq)
        confirmed = None
        if freq is not None and len(self.history) == self.confirm and len(set(self.history)) == 1:
            confirmed = config.FREQ_TO_DIRECTION[freq]
        return sc, freq, confirmed


def parse_args():
    p = argparse.ArgumentParser(description="Contrôle de la souris SSVEP en ligne")
    p.add_argument("--source", choices=["nic", "bridge"], default="nic",
                   help="nic (défaut) : lit directement le flux LSL NIC-EEG de NIC2 (ou le TCP avec --tcp) ; "
                        "bridge : lit le flux EnobioEEG relayé par enobio_to_lsl.py")
    add_source_args(p)
    p.add_argument("--use", dest="channels_used", default=None, metavar="O1,Oz,O2",
                   help="électrodes utilisées par la CCA en ligne (séparées par des virgules), "
                        "défaut config.ONLINE_CHANNELS (6 canaux occipitaux)")
    p.add_argument("--threshold", type=float, default=config.ONLINE_THRESHOLD)
    p.add_argument("--margin", type=float, default=config.ONLINE_MARGIN)
    p.add_argument("--confirm", type=int, default=config.ONLINE_CONFIRM)
    p.add_argument("--speed", type=int, default=config.ONLINE_SPEED_PX)
    p.add_argument("--window", type=float, default=config.WINDOW_SEC, help="longueur de la fenêtre CCA (secondes)")
    p.add_argument("--update", type=float, default=config.ONLINE_UPDATE_SEC, help="intervalle entre deux décisions (secondes)")
    p.add_argument("--dry-run", action="store_true", help="affiche seulement les décisions, sans bouger la souris")
    p.add_argument("--calibrate", action="store_true", help="affiche seulement les quatre corrélations, pour choisir le seuil")
    p.add_argument("--duration", type=float, default=0, help="arrêt automatique après ce nombre de secondes (0 = sans fin)")
    return p.parse_args()


def main():
    args = parse_args()
    channels = [c.strip() for c in args.channels_used.split(",")] if args.channels_used else config.ONLINE_CHANNELS
    src = LslSource(LSL_NAME, channels) if args.source == "bridge" else NicSource(args, channels)
    if args.threshold is None:
        args.threshold = round(0.30 + 0.02 * len(channels), 2)   # plus il y a de canaux, plus la corrélation au repos est élevée
        print(f"Seuil fixé automatiquement à {args.threshold} ({len(channels)} canaux ; modifiable avec --threshold)")
    mouse = Mouse(dry_run=args.dry_run or args.calibrate)
    decider = Decider(args.threshold, args.margin, args.confirm)

    n_win = int(round(args.window * config.FS))
    buf = np.zeros((0, len(channels)))
    n_new = 0
    n_update = int(round(args.update * config.FS))
    print(f"Canaux CCA : {channels}")
    print(f"Fenêtre {args.window} s, une décision toutes les {args.update} s ; seuil {args.threshold}, marge {args.margin}, "
          f"{args.confirm} confirmations consécutives, vitesse {args.speed} pixels/pas"
          + (" (affichage seulement, la souris ne bouge pas)" if mouse.dry_run else ""))
    print(f"Mise en mémoire tampon de {args.window} s de données ...")

    t_start = time.monotonic()
    counts = {d: 0 for d in DIR_VEC}
    try:
        while True:
            if args.duration and time.monotonic() - t_start > args.duration:
                break
            x = src.read()
            if len(x) == 0:
                continue
            buf = np.vstack([buf, x])[-n_win:]
            n_new += len(x)
            if len(buf) < n_win or n_new < n_update:
                continue
            n_new = 0

            sc, freq, direction = decider.step(buf.T)
            scores = "  ".join(f"{f}Hz={s:.2f}" for f, s in zip(config.FREQS, sc))
            if args.calibrate:
                print(f"{scores}   max {sc.max():.2f}")
                continue
            if direction:
                dx, dy = DIR_VEC[direction]
                pos = mouse.move(dx * args.speed, dy * args.speed)
                counts[direction] += 1
                print(f"{scores}  → {direction:5s}" + (f"  souris {pos}" if pos else ""))
            else:
                state = "en attente de confirmation" if freq else "immobile"
                print(f"{scores}  · {state}")
    except KeyboardInterrupt:
        pass
    print("Arrêt. Nombre de déplacements par direction : " + "  ".join(f"{d}={n}" for d, n in counts.items()))


if __name__ == "__main__":
    main()
