import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
from psychopy import visual, core, event
import csv
import random
import numpy as np
from datetime import datetime
from pylsl import StreamInfo, StreamOutlet, local_clock

# ========== Réglages de l'écran ==========
win = visual.Window(fullscr=True, size=(1920,1080), color="gray", monitor="test")

# Mesure de la fréquence de rafraîchissement : le clignotement est calculé sur la fréquence réelle (60/120/144/240 Hz conviennent)
# Si la mesure échoue ou donne une valeur anormale (par ex. 1000 Hz avec la synchronisation verticale désactivée),
# on ne devine pas : on quitte directement
COMMON_RATES = (59.94, 60, 75, 90, 120, 144, 165, 240)
actual = win.getActualFrameRate(nIdentical=20, nMaxFrames=240)
if actual is None or not any(abs(actual - r) <= 0.05 * r for r in COMMON_RATES):
    err = ("❌ Échec de la mesure de la fréquence de rafraîchissement (mesure : %s), l'expérience ne démarre pas.\n"
           "Fermez les autres programmes, branchez le secteur, vérifiez la fréquence de l'écran et la "
           "synchronisation verticale, puis relancez.") % (
        "aucune" if actual is None else f"{actual:.1f}Hz")
    print(err)
    visual.TextStim(win, text=err, color="white", height=0.06).draw()
    win.flip()
    core.wait(5)
    win.close()
    core.quit()
REFRESH = round(actual)
print(f"✅ Fréquence de rafraîchissement {REFRESH}Hz (mesure {actual:.2f}Hz)")

# Enregistre l'intervalle de chaque image pour compter les images perdues : un intervalle > 1,5 image compte comme une perte
win.recordFrameIntervals = True
win.refreshThreshold = 1.5 / REFRESH

# 4 carrés blancs, avec leur fréquence et la direction de la souris
# triggers : 1=10Hz (droite), 2=12Hz (haut), 3=15Hz (bas), 4=18Hz (gauche)
stim_list = [
    {"name":"10Hz", "freq":10, "code":1, "pos":(0.6,0)},
    {"name":"12Hz", "freq":12, "code":2, "pos":(0,0.6)},
    {"name":"15Hz", "freq":15, "code":3, "pos":(0,-0.6)},
    {"name":"18Hz", "freq":18, "code":4, "pos":(-0.6,0)},
]
for s in stim_list:
    s["stim"] = visual.Rect(win, pos=s["pos"], size=(0.3,0.3), fillColor="white")
    # cadre rouge : indique au sujet le carré à fixer
    s["cue"] = visual.Rect(win, pos=s["pos"], size=(0.36,0.36), lineColor="red",
                           lineWidth=6, fillColor=None)

# ========== Flux LSL de triggers ==========
# 0=fin d'essai, 1~4=fréquence cible, 99=fin de toute l'expérience
info = StreamInfo('SSVEP_trigger', 'Markers', 1, 0, 'int32', 'myuid1234')
outlet = StreamOutlet(info)

# ========== Paramètres de l'expérience (modifiables) ==========
cue_duration = 1    # cadre rouge pendant 1 s, le temps que le sujet déplace son regard
stim_duration = 6   # chaque stimulation clignote 6 s
rest_duration = 2   # 2 s de repos entre les essais
n_repeat = 10       # 10 fois par fréquence, soit 4*10=40 essais


def luminance(freq, frameN):
    # Modulation sinusoïdale : 10/12/15/18 Hz restent exacts sur un écran à 60 Hz
    # Opacité 0~1 sur fond gris : le carré varie entre gris et blanc (à opacité 0 il se confond avec le fond)
    return 0.5 * (1 + np.sin(2 * np.pi * freq * frameN / REFRESH))


def quit_experiment():
    # après l'envoi de 99, attendre 0,5 s que LSL transmette le dernier marqueur avant de quitter
    outlet.push_sample([99])
    core.wait(0.5)
    win.close()
    core.quit()


def check_escape(flickering=False):
    if 'escape' in event.getKeys():
        if flickering:
            outlet.push_sample([0])   # sortie en plein clignotement : envoyer d'abord le marqueur de fin
        quit_experiment()


# Fichier journal : les temps sont pris sur l'horloge LSL, sur le même axe temporel que le flux EEG
from pathlib import Path
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
# nom de fichier horodaté : un journal par exécution, sans écraser le précédent
log_filename = RAW_DIR / f"SSVEP_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
with open(log_filename, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["trial","target_freq","code","start_lsl_time","end_lsl_time","dropped_frames"])

# Ordre aléatoire : à chaque tour, les 4 fréquences apparaissent une fois, mélangées dans le tour
trial_order = []
for repeat in range(n_repeat):
    block = stim_list[:]
    random.shuffle(block)
    trial_order += block

# ========== Attente du départ ==========
msg = visual.TextStim(win, text=f"Fréquence de rafraîchissement {actual:.1f}Hz\n\n"
                                 "Espace pour commencer, Échap pour quitter", color="white")
msg.draw()
win.flip()
keys = event.waitKeys(keyList=["space", "escape"])
if "escape" in keys:
    quit_experiment()
event.clearEvents()   # vide les touches précédentes, pour qu'elles ne soient pas prises pour Échap
total_dropped = 0

# ========== Boucle principale de l'expérience ==========
for trial_count, target in enumerate(trial_order, start=1):

    # phase d'indication : les carrés ne clignotent pas, la cible a un cadre rouge
    cue_timer = core.CountdownTimer(cue_duration)
    while cue_timer.getTime() > 0:
        for s in stim_list:
            s["stim"].opacity = 1
            s["stim"].draw()
        target["cue"].draw()
        win.flip()
        check_escape()

    # phase de stimulation : les 4 carrés clignotent ensemble (comme pendant le contrôle en ligne), la cible garde son cadre rouge
    # le trigger est envoyé quand la première image s'affiche réellement, pour un temps plus précis
    start_time = {}
    win.callOnFlip(outlet.push_sample, [target["code"]])
    win.callOnFlip(lambda: start_time.setdefault("t", local_clock()))

    dropped_before = win.nDroppedFrames
    frameN = 0
    n_frames = int(stim_duration * REFRESH)
    while frameN < n_frames:
        for s in stim_list:
            s["stim"].opacity = luminance(s["freq"], frameN)
            s["stim"].draw()
        target["cue"].draw()
        win.flip()
        frameN +=1
        check_escape(flickering=True)

    # fin de la stimulation : envoi du trigger 0
    outlet.push_sample([0])
    end_time = local_clock()
    # les images perdues font baisser la fréquence réelle de clignotement : on le signale à chaque essai
    dropped = win.nDroppedFrames - dropped_before
    total_dropped += dropped
    print(f"essai {trial_count}/{len(trial_order)} {target['name']} : {dropped} image(s) perdue(s)"
          + ("" if dropped == 0 else "  ⚠ la fréquence réelle sera plus basse"))
    with open(log_filename, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([trial_count, target["name"], target["code"], start_time["t"], end_time, dropped])

    # phase de repos (les carrés disparaissent)
    rest_timer = core.CountdownTimer(rest_duration)
    while rest_timer.getTime()>0:
        win.flip()
        check_escape()

# fin de l'expérience
print(f"Expérience terminée, {total_dropped} image(s) perdue(s) au total, journal : {log_filename}")
quit_experiment()
