"""
Interface de stimulation pour le contrôle en ligne : les 4 carrés clignotants de SSVEP.py, mais avec le pointeur
de la souris Windows visible, pour voir directement à l'écran le pointeur déplacé par control/mouse_control.py.

La position des carrés correspond à la direction : droite 10 Hz, haut 12 Hz, bas 15 Hz, gauche 18 Hz
(voir config.FREQ_TO_DIRECTION).
Utilisation : & "c:\\Program Files\\PsychoPy\\python.exe" stimulus/SSVEP_online.py
Échap pour quitter.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    # Sous Windows (console non UTF-8), évite UnicodeEncodeError sur ✅ ⚠ µ quand la sortie est redirigée
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
from psychopy import visual, core, event
import numpy as np

# Création de la fenêtre en plein écran (pour le débogage, fullscr=False donne une fenêtre normale)
win = visual.Window(fullscr=True, size=(1920,1080), color="gray", monitor="test")
win.mouseVisible = True   # pointeur visible, pour voir dans quelle direction mouse_control.py le déplace
hint = visual.TextStim(win, text="Fixez un carré : la souris se déplace dans cette direction    Échap pour quitter",
                       pos=(0, -0.92), height=0.04, color="black", font="Arial")

# Vérification de la fréquence de rafraîchissement réelle
# Le clignotement est calculé sur la fréquence mesurée (60/120/144/240 Hz conviennent)
# Si la mesure échoue ou donne une valeur anormale (par ex. 1000 Hz avec la synchronisation verticale désactivée),
# on ne devine pas : on quitte directement
COMMON_RATES = (59.94, 60, 75, 90, 120, 144, 165, 240)
actual = win.getActualFrameRate(nIdentical=20, nMaxFrames=240)
if actual is None or not any(abs(actual - r) <= 0.05 * r for r in COMMON_RATES):
    err = ("❌ Échec de la mesure de la fréquence de rafraîchissement (mesure : %s), impossible de lancer le clignotement.\n"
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

# 4 carrés clignotants : position et fréquence
stim_right = visual.Rect(win, pos=(0.6,0), size=(0.3,0.3), fillColor="white")
stim_up = visual.Rect(win, pos=(0,0.6), size=(0.3,0.3), fillColor="white")
stim_down = visual.Rect(win, pos=(0,-0.6), size=(0.3,0.3), fillColor="white")
stim_left = visual.Rect(win, pos=(-0.6,0), size=(0.3,0.3), fillColor="white")


def luminance(freq, frameN):
    # Modulation sinusoïdale : l'opacité varie entre 0 et 1 à la fréquence freq
    # Sur fond gris, le carré varie entre gris et blanc (à opacité 0 il se confond avec le fond)
    # 18 Hz ne correspond pas à un nombre entier d'images sur un écran 60 Hz ; l'échantillonnage sinusoïdal donne quand même la bonne fréquence
    return 0.5 * (1 + np.sin(2 * np.pi * freq * frameN / REFRESH))


frameN = 0
while True:
    stim_right.opacity = luminance(10, frameN)   # 10 Hz
    stim_up.opacity = luminance(12, frameN)      # 12 Hz
    stim_down.opacity = luminance(15, frameN)    # 15 Hz
    stim_left.opacity = luminance(18, frameN)    # 18 Hz

    stim_right.draw()
    stim_up.draw()
    stim_down.draw()
    stim_left.draw()
    hint.draw()
    win.flip()
    frameN +=1

    # sortie avec Échap
    keys = event.getKeys()
    if 'escape' in keys:
        break

win.close()
core.quit()
