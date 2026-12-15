"""Der Gang mit Stichgängen: ein Vehikel, in dem eine Abweichung vom Weg des Experten billig oder teuer sein kann.

Ein Hauptgang aus `laenge` Feldern (Start links, Ziel rechts, unterste Zeile); alle `abstand` Spalten geht ein Stichgang der Tiefe `tiefe` nach oben ab.
Der Experte bleibt im Hauptgang. Zwei Arten:

* **Sackgasse:** aus einem Stichgang kommt man zurück (Richtung Süden).
* **Einbahn:** im Stichgang gibt es kein Zurück; wer hineingerät, bleibt bis zum Horizont dort und zahlt -1 je Schritt.

Rutschen (Wahrscheinlichkeit `p`) und Belohnung wie im Labyrinth (-1 je Schritt, +9 beim Betreten des Ziels). Das Ergebnis ist ein `Labyrinth`, die Lerner und die
Bewertung laufen darauf unverändert."""

import numpy as np

from labyrinth import AKTIONEN, Labyrinth, _SCHRITT

TIEFE = 6
ABSTAND = 4


def baue_gang(laenge: int, p: float, einbahn: bool, tiefe: int = TIEFE, abstand: int = ABSTAND) -> Labyrinth:
    zeilen = tiefe + 1
    unten = zeilen - 1
    stich_spalten = list(range(abstand, laenge - 1, abstand))
    frei = {(unten, c) for c in range(laenge)} | {(unten - k, c) for c in stich_spalten for k in range(1, tiefe + 1)}
    zellen = tuple(sorted(frei))
    index = {z: i for i, z in enumerate(zellen)}
    S = len(zellen)
    start, ziel = index[(unten, 0)], index[(unten, laenge - 1)]
    P = np.zeros((S, 4, S))
    R = np.zeros((S, 4))
    for s, (r, c) in enumerate(zellen):
        for a in AKTIONEN:
            if s == ziel:
                P[s, a, s] = 1.0
                continue
            for richtung, gewicht in ((a, 1.0 - p), ((a + 1) % 4, p / 2), ((a - 1) % 4, p / 2)):
                if gewicht == 0.0:
                    continue
                t = (r + _SCHRITT[richtung][0], c + _SCHRITT[richtung][1])
                gesperrt = t not in index or (einbahn and r < unten and richtung == 2)
                if gesperrt:
                    t = (r, c)
                P[s, a, index[t]] += gewicht
                R[s, a] += gewicht * (9.0 if index[t] == ziel else -1.0)
    wand = np.ones((zeilen, laenge), dtype=bool)
    for r, c in zellen:
        wand[r, c] = False
    return Labyrinth(zeilen, laenge, float(p), wand, zellen, start, ziel, P, R, np.array(zellen, dtype=float))


def stichgang_zustaende(lab: Labyrinth) -> np.ndarray:
    """bool je Zustand: liegt in einem Stichgang (nicht in der untersten Zeile)."""
    return np.array([r < lab.zeilen - 1 for r, _c in lab.zellen])
