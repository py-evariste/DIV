"""
Enobio (via le logiciel NIC / NIC2) → flux EEG LSL

Réglages NIC2 (2.1.x) :
    Mode A, LSL (par défaut, recommandé) : Protocol Settings → activer LSL (désactivé par défaut depuis la 2.1),
        nom de l'outlet « NIC ». NIC2 crée quatre flux NIC-EEG / NIC-Markers / NIC-Accelerometer / NIC-Quality ;
        ce script lit NIC-EEG par défaut (autre nom d'outlet : ajouter --from-lsl <nom>). L'unité est lue dans
        la description du flux ; si elle est absente, elle est déduite de l'ordre de grandeur des valeurs.
    Mode B, TCP (avec --tcp) : dans NIC2 2.1.4.4, le TCP exige un certificat serveur + une clé API ; sans
        configuration, NIC2 affiche "TCP server could not be started". --tls / --cafile / --api-key sont
        expérimentaux (le format d'authentification n'est pas public).
        L'ancien NIC 1.x et fake_nic.py utilisent du TCP simple : --tcp suffit.

Ce script lit l'EEG brut, sélectionne par nom d'électrode les canaux config.BRIDGE_CHANNELS (par défaut les
6 canaux occipitaux O1 Oz O2 PO3 Pz PO4 ; par nom si le flux NIC2 contient les noms des canaux, sinon dans
l'ordre de config.ENOBIO_LAYOUT), convertit les nV en µV, rééchantillonne de 500 Hz à 250 Hz (config.FS),
puis publie le flux LSL "EnobioEEG" (type EEG). Les fichiers enregistrés contiennent les noms des canaux ;
hors ligne, dataset.py sélectionne O1/O2 selon config.CH_NAMES.

Flux d'octets du serveur TCP de l'ancien NIC (port 1234 par défaut, voir manuel NIC 1.4.6 p. 44-45 ;
identique aux deux scripts MATLAB officiels de E:\\Matlab Tools) :
    chaque échantillon = N int32 (big-endian, en nV), N = nombre de canaux (Enobio 8 → 8, Enobio 20 → 20)
    les échantillons sont envoyés à la suite, à 500 Hz
    si l'option « inclure les markers dans le flux TCP » est cochée dans NIC, chaque échantillon est suivi
    d'un int32 supplémentaire (trigger) : il faut alors ajouter --with-markers, sinon les canaux sont décalés.

Utilisation (ouvrir d'abord NIC2, connecter l'Enobio, démarrer le streaming) :
    python acquisition/enobio_to_lsl.py                       # lit le flux LSL NIC-EEG de NIC2 (par défaut)
    python acquisition/enobio_to_lsl.py --raw                 # sans sélection par nom : tous les canaux CH1..CHN
    python acquisition/enobio_to_lsl.py --tcp                 # TCP de l'ancien NIC (NIC_HOST/NIC_PORT de config)
    python acquisition/enobio_to_lsl.py --tcp --with-markers --channels 20
Sans casque : lancer d'abord python acquisition/fake_nic.py (simule le flux LSL de NIC2), puis ce script.

Remarque : si NIC publie aussi son propre flux LSL, il y a deux flux EEG sur le PC.
record_session.py et live_view.py cherchent en priorité le flux nommé "EnobioEEG", il n'y a donc pas de conflit.

Dépendances : pip install pylsl numpy
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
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

LSL_NAME = "EnobioEEG"


# ---------------- Décodage du flux d'octets NIC (sans pylsl, pour pouvoir le tester seul) ----------------
class NicParser:
    """Recolle les blocs d'octets de longueur quelconque reçus en TCP et les découpe en échantillons complets.

    feed(bytes) → tableau float (n, N) en µV ; la fin incomplète est conservée pour l'appel suivant.
    """

    def __init__(self, n_channels, with_markers=False):
        self.n_channels = n_channels
        self.n_cols = n_channels + (1 if with_markers else 0)
        self.sample_bytes = 4 * self.n_cols
        self.buf = b""
        self.last_triggers = np.zeros(0, dtype=np.int64)

    def feed(self, data):
        self.buf += data
        n = len(self.buf) // self.sample_bytes
        if n == 0:
            return np.zeros((0, self.n_channels))
        raw = np.frombuffer(self.buf[: n * self.sample_bytes], dtype=">i4").reshape(n, self.n_cols)
        self.buf = self.buf[n * self.sample_bytes:]
        if self.n_cols > self.n_channels:
            self.last_triggers = raw[:, -1].astype(np.int64)
        return raw[:, : self.n_channels].astype(np.float64) / 1000.0   # nV → µV


class NicLslReader:
    """Lit le flux EEG LSL publié par NIC2 lui-même (activer LSL dans Protocol Settings et nommer l'outlet ;
    NIC2 crée alors quatre flux "<nom>-EEG", "<nom>-Markers", "<nom>-Accelerometer", "<nom>-Quality").

    read() → (n, N) en µV, à la fréquence d'origine de NIC2 (Enobio : 500 Hz).
    Unité : d'abord l'attribut unit de la description du flux ; à défaut, l'ordre de grandeur des valeurs
    (plusieurs milliers ou plus → nV).
    """

    def __init__(self, name, timeout=None):
        from pylsl import StreamInlet, resolve_byprop
        full = name if name.endswith("-EEG") else f"{name}-EEG"
        print(f"Recherche du flux LSL de NIC2 \"{full}\" (NIC2 → Protocol Settings → activer LSL, nom de l'outlet \"{name}\") ...")
        t0 = time.monotonic()
        while True:
            found = resolve_byprop("name", full, timeout=2)
            if found:
                break
            if timeout and time.monotonic() - t0 > timeout:
                raise SystemExit(f"Flux LSL \"{full}\" introuvable")
            print("   Pas encore trouvé, on attend ...")
        self.inlet = StreamInlet(found[0], max_buflen=10)
        info = self.inlet.info()
        self.fs = int(round(info.nominal_srate()))
        self.n_channels = info.channel_count()
        units, self.labels = [], []
        ch = info.desc().child("channels").child("channel")
        for _ in range(self.n_channels):
            units.append((ch.child_value("unit") or "").lower())
            self.labels.append(ch.child_value("label") or "")
            ch = ch.next_sibling()
        if any(self.labels):
            print(f"   Noms des canaux NIC2 : {self.labels}")
        u = units[0] if units else ""
        if "nano" in u or u == "nv":
            self.scale = 1e-3
        elif "micro" in u or u in ("uv", "µv"):
            self.scale = 1.0
        else:
            self.scale = None          # décidé à l'arrivée des premières données
        print(f"✅ Connecté à {full} : {self.n_channels} canaux, {self.fs} Hz, unité \"{u or 'non indiquée'}\"")

    def read(self, timeout=0.05):
        data, _ = self.inlet.pull_chunk(timeout=timeout)
        x = np.asarray(data, dtype=float).reshape(-1, self.n_channels)
        if self.scale is None:
            # Unité absente du flux : on accumule 0,5 s de données et on décide selon l'ordre de grandeur
            # (en µV l'EEG reste en général sous quelques centaines ; en nV il dépasse plusieurs milliers)
            self._pending = np.vstack([getattr(self, "_pending", np.zeros((0, self.n_channels))), x])
            if len(self._pending) < 250:
                return np.zeros((0, self.n_channels))
            x, self._pending = self._pending, None
            self.scale = 1e-3 if np.median(np.abs(x)) > 2000 else 1.0
            print(f"   Unité absente du flux, déduite de l'ordre de grandeur : {'nV' if self.scale < 1 else 'µV'}")
        return x * self.scale


def select_channels(names, labels, n_channels):
    """Trouve les numéros de colonne (à partir de 0) des électrodes names (ex. ["O1", "O2"]) dans les données brutes.

    D'abord par les noms de canaux du flux LSL (NIC2 y écrit en général la position des électrodes) ; si le flux
    n'a pas de noms ou qu'une électrode manque, on utilise l'ordre de config.ENOBIO_LAYOUT (positions des
    canaux 1..N dans le protocole NIC2).
    """
    low = [(l or "").strip().lower() for l in labels]
    if any(low) and all(n.lower() in low for n in names):
        idx, how = [low.index(n.lower()) for n in names], "par les noms de canaux NIC2"
    else:
        layout = [c.lower() for c in config.ENOBIO_LAYOUT]
        missing = [n for n in names if n.lower() not in layout]
        if missing:
            raise SystemExit(f"Électrodes {missing} absentes de config.ENOBIO_LAYOUT {config.ENOBIO_LAYOUT}")
        idx, how = [layout.index(n.lower()) for n in names], "dans l'ordre de config.ENOBIO_LAYOUT"
        if any(low):
            print(f"!!!!!! Les noms de canaux NIC2 {labels} ne correspondent pas à {names} ; on utilise l'ordre de "
                  f"config.ENOBIO_LAYOUT. Vérifiez la position des électrodes dans le protocole NIC2")
    if max(idx) >= n_channels:
        raise SystemExit(f"Le canal n° {max(idx) + 1} est nécessaire, mais les données n'ont que {n_channels} canaux")
    print("   Canaux utilisés : " + "  ".join(f"{n}=ch{i + 1}" for n, i in zip(names, idx)) + f" ({how})")
    return idx


class Decimator:
    """Sous-échantillonnage d'un facteur entier : moyenne de chaque groupe de factor points
    (passe-bas simple + décimation).

    Pour 500 → 250 Hz, la moyenne de deux points s'annule à 125 Hz et n'affecte presque pas le SSVEP à 6–45 Hz
    (moins de 0,5 dB d'atténuation à 18 Hz, environ 1,8 dB sur l'harmonique à 36 Hz ; la CCA ne regarde que
    la corrélation et n'est pas affectée).
    """

    def __init__(self, factor):
        self.factor = factor
        self.rest = None

    def feed(self, x):
        if self.factor == 1:
            return x
        if self.rest is not None and len(self.rest):
            x = np.vstack([self.rest, x])
        n = len(x) // self.factor * self.factor
        self.rest = x[n:]
        if n == 0:
            return np.zeros((0, x.shape[1]))
        return x[:n].reshape(-1, self.factor, x.shape[1]).mean(axis=1)


# ---------------- Programme principal ----------------
def add_source_args(p):
    """Arguments de source de données (communs à enobio_to_lsl.py et control/mouse_control.py)."""
    g = p.add_argument_group("Source de données (par défaut : flux LSL de NIC2)")
    g.add_argument("--from-lsl", metavar="OUTLET", default=config.NIC2_LSL_OUTLET,
                   help=f"nom de l'outlet LSL saisi dans NIC2 ; lit \"<OUTLET>-EEG\" (défaut {config.NIC2_LSL_OUTLET})")
    g.add_argument("--tcp", action="store_true", help="utiliser le serveur TCP de NIC (ancien NIC, ou fake_nic.py)")
    g.add_argument("--host", default=config.NIC_HOST, help="TCP : adresse IP du PC qui exécute NIC")
    g.add_argument("--port", type=int, default=config.NIC_PORT, help="TCP : port")
    g.add_argument("--channels", type=int, default=config.ENOBIO_N_CHANNELS, help="TCP : nombre de canaux de l'Enobio (8 ou 20)")
    g.add_argument("--with-markers", action="store_true", help="TCP : le flux contient une colonne de markers")
    g.add_argument("--tls", action="store_true",
                   help="TCP : connexion TLS (Server Certificate de NIC2 2.1.4.4). Expérimental")
    g.add_argument("--cafile", default=None, help="TCP+TLS : certificat serveur téléchargé (DOWNLOAD) dans NIC2, pour la vérification")
    g.add_argument("--api-key", default=None,
                   help="TCP : clé API de NIC2, envoyée comme première ligne après connexion. "
                        "Expérimental : NIC2 ne documente pas le format d'authentification")
    return p


def parse_args():
    p = argparse.ArgumentParser(description="Enobio (NIC2 LSL / NIC TCP) → LSL \"EnobioEEG\"")
    add_source_args(p)
    p.add_argument("--raw", action="store_true", help="publier tous les canaux CH1..CHN, sans sélection par nom")
    p.add_argument("--name", default=LSL_NAME, help="nom du flux LSL publié")
    return p.parse_args()


class TcpReader:
    """Se connecte au serveur TCP de NIC/NIC2 (EEG brut, binaire), avec reconnexion automatique.
    read() → (n, N) en µV."""

    def __init__(self, host, port, n_channels, with_markers, tls=False, cafile=None, api_key=None):
        self.addr, self.n_channels, self.with_markers = (host, port), n_channels, with_markers
        self.tls, self.cafile, self.api_key = tls, cafile, api_key
        self.n_samples, self.warned = 0, False
        self._connect()

    def _open(self):
        s = socket.create_connection(self.addr, timeout=5)
        if self.tls:
            import ssl
            if self.cafile:
                ctx = ssl.create_default_context(cafile=self.cafile)
                ctx.check_hostname = False          # le certificat NIC2 est en général auto-signé, connexion par IP
            else:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE     # sans certificat fourni, pas de vérification (PC local / réseau de confiance uniquement)
                print("   Attention : le certificat du serveur TLS n'est pas vérifié "
                      "(--cafile permet d'indiquer le certificat téléchargé dans NIC2)")
            s = ctx.wrap_socket(s, server_hostname=self.addr[0])
            print(f"   Négociation TLS réussie : {s.version()}")
        if self.api_key:
            s.sendall((self.api_key.strip() + "\n").encode())
        return s

    def _connect(self):
        host, port = self.addr
        while True:
            try:
                self.sock = self._open()
                self.sock.settimeout(0.05)
                break
            except OSError as e:
                print(f"   Connexion impossible à NIC {host}:{port} ({e}) : NIC est-il ouvert ? Le serveur TCP est-il activé ? "
                      f"L'Enobio est-il en streaming ? Nouvel essai dans 2 s ...")
                time.sleep(2)
        self.parser = NicParser(self.n_channels, self.with_markers)
        self.t_last = time.monotonic()
        print(f"✅ Connecté à NIC {host}:{port}")

    def read(self):
        try:
            data = self.sock.recv(65536)
        except socket.timeout:
            if time.monotonic() - self.t_last > 2:
                print("!!!!!! Aucune donnée depuis 2 s : l'Enobio est-il toujours en streaming dans NIC ?")
                self.t_last = time.monotonic()
            return np.zeros((0, self.n_channels))
        except OSError:
            data = b""
        if not data:
            print("!!!!!! Connexion à NIC perdue, reconnexion ...")
            self.sock.close()
            time.sleep(1)
            self._connect()
            return np.zeros((0, self.n_channels))
        self.t_last = time.monotonic()
        x = self.parser.feed(data)
        self.n_samples += len(x)
        # Vérification des premières secondes : l'EEG n'atteint jamais ±100 mV ; des valeurs trop grandes signifient
        # que le nombre de colonnes par échantillon est faux (réglages de format incohérents).
        # De plus, un EEG en nV entiers ne vaut presque jamais exactement 0 : beaucoup de 0 indiquent que la colonne
        # des markers (surtout des 0) est lue comme un canal
        if (not self.warned and len(x) >= 20 and self.n_samples < 5000
                and (np.median(np.abs(x)) > 1e5 or np.mean(x == 0) > 0.05)):
            print("!!!!!! Les données semblent incorrectes (valeurs anormales ou beaucoup de 0), comme si les colonnes "
                  "étaient décalées. Vérifiez les réglages du serveur TCP de NIC2 (roue dentée) :\n"
                  "       format binaire (ne pas cocher ASCII), ne pas cocher timestamps ; si markers est coché, "
                  "ajoutez --with-markers ;\n"
                  "       nombre de canaux identique à --channels. Ou utilisez le LSL de NIC2 : --from-lsl <nom de l'outlet>")
            self.warned = True
        return x

    def close(self):
        self.sock.close()


def make_reader(args):
    """Renvoie le lecteur d'EEG brut selon les arguments : flux LSL de NIC2 (par défaut) ou TCP (--tcp).
    Renvoie (reader, fs)."""
    if args.tcp:
        return (TcpReader(args.host, args.port, args.channels, args.with_markers,
                          args.tls, args.cafile, args.api_key), config.ENOBIO_FS)
    r = NicLslReader(args.from_lsl)
    return r, r.fs


def main():
    args = parse_args()
    from pylsl import StreamInfo, StreamOutlet, local_clock   # pylsl n'est nécessaire qu'à l'exécution réelle

    reader, fs_in = make_reader(args)
    n_ch = getattr(reader, "n_channels", args.channels)
    if fs_in % config.FS:
        raise SystemExit(f"La fréquence d'entrée {fs_in} Hz n'est pas un multiple entier de FS={config.FS}")
    factor = fs_in // config.FS

    if args.raw:
        labels, idx = [f"CH{i + 1}" for i in range(n_ch)], list(range(n_ch))
    else:
        labels = list(config.BRIDGE_CHANNELS)
        idx = select_channels(labels, getattr(reader, "labels", []), n_ch)

    info = StreamInfo(args.name, "EEG", len(labels), config.FS, "float32", f"enobio-{n_ch}")
    chans = info.desc().append_child("channels")
    for lab in labels:
        c = chans.append_child("channel")
        c.append_child_value("label", lab)
        c.append_child_value("unit", "microvolts")
        c.append_child_value("type", "EEG")
    info.desc().append_child_value("manufacturer", "Neuroelectrics")
    outlet = StreamOutlet(info, chunk_size=10, max_buffered=360)
    print(f"Flux LSL \"{args.name}\" : {labels}, {config.FS} Hz (entrée {fs_in} Hz ÷ {factor})")

    dec = Decimator(factor)
    dt = 1.0 / config.FS
    t_next = None          # instant LSL du prochain échantillon publié (incrémenté régulièrement selon le nombre d'échantillons)
    n_out, t_report, n_report = 0, time.monotonic(), 0
    try:
        while True:
            x = reader.read()
            if len(x) == 0:
                continue
            y = dec.feed(x[:, idx])
            if len(y) == 0:
                continue

            # Horodatage : réparti régulièrement selon le nombre d'échantillons ; si l'écart avec l'heure d'arrivée
            # devient trop grand (> 0,2 s, par ex. après un blocage ou une reconnexion), on réaligne
            now = local_clock()
            if t_next is None or abs(t_next + (len(y) - 1) * dt - now) > 0.2:
                t_next = now - (len(y) - 1) * dt
            ts = t_next + np.arange(len(y)) * dt
            t_next = ts[-1] + dt
            outlet.push_chunk(y.astype(np.float32).tolist(), ts.tolist())

            n_out += len(y)
            n_report += len(y)
            el = time.monotonic() - t_report
            if el >= 5:
                rms = np.sqrt(np.mean(y ** 2, axis=0))
                print(f"   {n_report / el:6.1f} Hz | RMS du dernier bloc (µV) : "
                      + "  ".join(f"{lab}={r:.1f}" for lab, r in zip(labels, rms)))
                t_report, n_report = time.monotonic(), 0
    except KeyboardInterrupt:
        print(f"Arrêt ; {n_out} échantillons publiés au total")


if __name__ == "__main__":
    main()
