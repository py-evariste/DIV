"""
Simulateur de NIC2 : permet de tester toute la chaîne sans porter l'Enobio.

Deux modes, comme le vrai logiciel :
    par défaut (LSL) : comme NIC2 avec LSL activé, publie le flux LSL "NIC-EEG" (N canaux, 500 Hz, float32,
                       en nV, sans unité dans la description du flux, pour tester la détection automatique
                       de l'unité). Nécessite pip install pylsl.
    --tcp            : comme l'ancien NIC, envoie à 500 Hz N int32 (big-endian, nV) sur un port TCP
                       (1234 par défaut) ; avec --with-markers, chaque échantillon est suivi d'une colonne
                       de trigger. Ne nécessite pas pylsl.

Signal simulé (chaque canal par rapport à la référence) : bruit de fond + rythme alpha + secteur 50 Hz,
plus le SSVEP de la fréquence fixée (fondamentale + 2e harmonique) sur les électrodes de config.ENOBIO_LAYOUT
(le plus fort sur Oz, plus faible en pariéto-occipital).
En mode LSL, les noms des canaux (O1, Oz, O2 ...) sont écrits dans le flux, sauf avec --no-labels.

Utilisation :
    python acquisition/fake_nic.py                     # simule le LSL de NIC2, regard fixé sur 10 Hz
    python acquisition/fake_nic.py --freq 15 --amp 6
    python acquisition/fake_nic.py --freq 0            # aucun carré regardé
    python acquisition/fake_nic.py --follow-markers    # change de fréquence selon les triggers de PsychoPy
    python acquisition/fake_nic.py --tcp               # simule le TCP de l'ancien NIC
Puis dans un autre terminal :
    python control/mouse_control.py --dry-run          # ou python acquisition/enobio_to_lsl.py
    (en mode --tcp, ajouter --tcp aux deux)
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import argparse
import socket
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
import config                                   # noqa: E402

BLOCK = 20                 # 20 échantillons par envoi (40 ms), comme Ns dans l'exemple MATLAB officiel


def parse_args():
    p = argparse.ArgumentParser(description="Simulateur NIC2 (LSL) / NIC (TCP)")
    p.add_argument("--tcp", action="store_true", help="simuler le serveur TCP de l'ancien NIC au lieu du LSL de NIC2")
    p.add_argument("--outlet", default=config.NIC2_LSL_OUTLET, help="mode LSL : nom de l'outlet (publie <nom>-EEG)")
    p.add_argument("--no-labels", action="store_true",
                   help="mode LSL : pas de noms de canaux dans le flux (teste la recherche des canaux par ordre)")
    p.add_argument("--port", type=int, default=config.NIC_PORT, help="mode TCP : port")
    p.add_argument("--channels", type=int, default=config.ENOBIO_N_CHANNELS)
    p.add_argument("--freq", type=float, default=10.0, help="fréquence fixée simulée, 0 = aucun carré regardé")
    p.add_argument("--amp", type=float, default=3.0, help="amplitude du SSVEP (µV)")
    p.add_argument("--noise", type=float, default=8.0, help="écart-type du bruit de fond (µV)")
    p.add_argument("--with-markers", action="store_true", help="mode TCP : ajoute une colonne de trigger après chaque échantillon")
    p.add_argument("--follow-markers", action="store_true",
                   help="change de fréquence selon le flux LSL de triggers SSVEP_trigger du programme de stimulation "
                        "(1~4 → fréquence correspondante, 0 → aucun carré)")
    return p.parse_args()


class Generator:
    def __init__(self, args):
        self.args = args
        self.fs = config.ENOBIO_FS
        self.rng = np.random.default_rng()
        # Amplitude relative du SSVEP sur chaque électrode (maximale sur Oz, décroissante sur les côtés et vers le haut),
        # placée dans l'ordre de config.ENOBIO_LAYOUT
        weights = {"oz": 1.2, "o1": 1.0, "o2": 0.95, "poz": 0.7, "pz": 0.4, "po3": 0.6, "po4": 0.6, "po7": 0.5, "po8": 0.5}
        self.ssvep_w = np.zeros(args.channels)
        for i, name in enumerate(config.ENOBIO_LAYOUT[: args.channels]):
            self.ssvep_w[i] = weights.get(name.lower(), 0.0)
        self.freq = args.freq
        self.n = 0
        self.mk_inlet = None
        if args.follow_markers:
            from pylsl import StreamInlet, resolve_byprop
            print("En attente du flux de triggers SSVEP_trigger (lancer SSVEP_offline_acquire.py) ...")
            self.mk_inlet = StreamInlet(resolve_byprop("name", "SSVEP_trigger", timeout=60)[0])

    def block(self):
        """Bloc suivant (BLOCK, N) du signal, en nV."""
        if self.mk_inlet is not None:
            code, _ = self.mk_inlet.pull_sample(timeout=0.0)
            if code is not None:
                c = int(code[0])
                if c in config.TRIGGER_TO_FREQ:
                    self.freq = config.TRIGGER_TO_FREQ[c]
                elif c == 0:
                    self.freq = 0
                print(f"   trigger {c} → regard sur {self.freq} Hz")
        a = self.args
        t = (self.n + np.arange(BLOCK)) / self.fs
        common = 10 * np.sin(2 * np.pi * 10.5 * t + 0.3) + 20 * np.sin(2 * np.pi * 50 * t)
        x = self.rng.normal(0, a.noise, (BLOCK, a.channels)) + common[:, None]
        if self.freq > 0:
            s = a.amp * (np.sin(2 * np.pi * self.freq * t) + 0.5 * np.sin(2 * np.pi * 2 * self.freq * t + 0.7))
            x += s[:, None] * self.ssvep_w[None, :]
        self.n += BLOCK
        return np.round(x * 1000)          # µV → nV


def paced(gen):
    """Produit les blocs de données au rythme réel de 500 Hz."""
    t0 = time.perf_counter()
    n0 = gen.n
    while True:
        yield gen.block()
        wait = t0 + (gen.n - n0) / gen.fs - time.perf_counter()
        if wait > 0:
            time.sleep(wait)


def run_lsl(args, gen):
    from pylsl import StreamInfo, StreamOutlet
    name = f"{args.outlet}-EEG"
    info = StreamInfo(name, "EEG", args.channels, gen.fs, "float32", "fake-nic2")
    if not args.no_labels:
        chans = info.desc().append_child("channels")
        for i in range(args.channels):
            lab = config.ENOBIO_LAYOUT[i] if i < len(config.ENOBIO_LAYOUT) else f"CH{i + 1}"
            chans.append_child("channel").append_child_value("label", lab)
    print(f"Flux LSL NIC2 simulé \"{name}\" : {args.channels} canaux, {gen.fs} Hz, en nV, regard sur {args.freq} Hz")
    outlet = StreamOutlet(info, chunk_size=BLOCK)
    for blk in paced(gen):
        outlet.push_chunk(blk.astype(np.float32).tolist())


def run_tcp(args, gen):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(f"NIC TCP simulé sur 127.0.0.1:{args.port}, {args.channels} canaux, {gen.fs} Hz, regard sur {args.freq} Hz")
    while True:
        conn, addr = srv.accept()
        print(f"✅ Client connecté {addr}")
        try:
            for cols in paced(gen):
                if args.with_markers:
                    cols = np.hstack([cols, np.zeros((BLOCK, 1))])
                conn.sendall(cols.astype(">i4").tobytes())     # int32 big-endian (hstack repasse en little-endian, d'où la conversion à la fin)
        except (ConnectionError, OSError):
            print("Client déconnecté, en attente d'une nouvelle connexion ...")
            conn.close()


def main():
    args = parse_args()
    gen = Generator(args)
    try:
        run_tcp(args, gen) if args.tcp else run_lsl(args, gen)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
