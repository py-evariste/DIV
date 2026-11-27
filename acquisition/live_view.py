"""
Visualisation de l'EEG en temps réel (équivalent de Code/computer/plot_data.py du projet de référence)

Lit le flux LSL publié par enobio_to_lsl.py, ce qui permet de tourner en même temps que record_session.py.
En haut : le signal des 5 dernières secondes (filtré 1~45 Hz pour la lisibilité) ;
en bas : la densité spectrale de puissance des 4 dernières secondes, avec 10/12/15/18 Hz en pointillés rouges :
en fixant un carré, un pic doit apparaître à la fréquence correspondante.

Usages :
    1. Contrôler le contact des électrodes : le signal doit osciller dans quelques dizaines de µV,
       et non être une ligne plate ou un énorme signal carré
    2. Contrôler le 50 Hz : la puissance à 50 Hz ne doit pas être excessive (le graphique s'arrête à 45 Hz ;
       regarder si le signal présente des oscillations très serrées)
    3. Contrôler le SSVEP : lancer stimulus/SSVEP.py, fixer un carré et observer le pic dans le spectre

Utilisation (lancer d'abord enobio_to_lsl.py) :
    python acquisition/live_view.py
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.signal import butter, sosfiltfilt, welch
from pylsl import StreamInlet, resolve_byprop

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "preprocessing"))
import config   # noqa: E402

SHOW_SEC = 5
PSD_SEC = 4


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]   # polices du titre
    print("Recherche du flux EnobioEEG (lancer d'abord enobio_to_lsl.py) ...")
    streams = resolve_byprop("name", "EnobioEEG", timeout=10) or resolve_byprop("type", "EEG", timeout=2)
    if not streams:
        print("❌ Aucun flux EEG trouvé")
        return
    inlet = StreamInlet(streams[0])
    info = inlet.info()
    fs = int(info.nominal_srate())
    n_ch = info.channel_count()
    names = []
    ch = info.desc().child("channels").child("channel")
    for _ in range(n_ch):
        names.append(ch.child_value("label") or f"CH{len(names) + 1}")
        ch = ch.next_sibling()
    print(f"✅ {info.name()} : {names}, {fs} Hz")

    buf = np.zeros((n_ch, fs * SHOW_SEC))
    sos = butter(4, [1, 45], btype="bandpass", fs=fs, output="sos")
    t = np.arange(buf.shape[1]) / fs - SHOW_SEC

    fig, (ax_wave, ax_psd) = plt.subplots(2, 1, figsize=(10, 8))
    wave_lines = [ax_wave.plot(t, buf[i] + 0, lw=0.8, label=names[i])[0] for i in range(n_ch)]
    ax_wave.set_xlabel("time (s)")
    ax_wave.set_ylabel("µV (1–45 Hz, offset per channel)")
    ax_wave.legend(loc="upper left")
    psd_lines = [ax_psd.semilogy([1], [1], label=names[i])[0] for i in range(n_ch)]
    for f in config.FREQS:
        ax_psd.axvline(f, color="r", ls="--", lw=0.8)
    ax_psd.set_xlim(3, 45)
    ax_psd.set_xlabel("frequency (Hz)")
    ax_psd.set_ylabel("PSD (µV²/Hz)")
    ax_psd.legend(loc="upper right")
    title = fig.suptitle("")

    def update(_):
        nonlocal buf
        data, ts = inlet.pull_chunk(timeout=0.0, max_samples=fs * SHOW_SEC)
        if ts:
            new = np.asarray(data).T
            buf = np.concatenate([buf, new], axis=1)[:, -fs * SHOW_SEC:]
        shown = sosfiltfilt(sos, buf, axis=-1)
        spread = max(20.0, 4 * np.std(shown))
        for i, line in enumerate(wave_lines):
            line.set_ydata(shown[i] - i * spread)
        ax_wave.set_ylim(-(n_ch - 0.5) * spread, 0.5 * spread)
        f, p = welch(buf[:, -fs * PSD_SEC:], fs=fs, nperseg=fs * 2, axis=-1)
        for i, line in enumerate(psd_lines):
            line.set_data(f, p[i] + 1e-12)
        band = (f >= 3) & (f <= 45)
        ax_psd.set_ylim(p[:, band].min() * 0.5 + 1e-12, p[:, band].max() * 2 + 1e-12)
        # parmi les 4 fréquences de stimulation, indiquer celle qui a la plus forte puissance
        k = int(np.argmax([p[:, np.argmin(abs(f - fr))].mean() for fr in config.FREQS]))
        title.set_text(f"Fréquence de stimulation au pic le plus fort : {config.FREQS[k]} Hz")
        return wave_lines + psd_lines + [title]

    _anim = FuncAnimation(fig, update, interval=200, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
