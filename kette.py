"""Die Kette mit unumkehrbarem Fehler: das einfachste Beispiel, in dem sich ein Fehler quadratisch in T aufsummiert.

Zwei Zustände: **auf Kurs** (Kosten 0) und **Falle** (Kosten 1 je Zeitpunkt, absorbierend). In jedem Schritt auf Kurs wählt der Lerner mit der Wahrscheinlichkeit
ε die falsche Aktion und landet in der Falle; der Experte bleibt immer auf Kurs. Die Kosten liegen in [0, 1], ε ist der Fehler je Schritt unter der Verteilung des
Experten: die Voraussetzungen von Theorem 2.1 in Ross et al. (2011), dessen Schranke T² · ε hier also gilt.

Regret(T) = Summe über t < T der Wahrscheinlichkeit, zum Zeitpunkt t in der Falle zu sein = Summe (1 - (1 - ε)^t) = T - (1 - (1 - ε)^T) / ε."""

import itertools

import numpy as np

from vvs_rng import SplitMix64


def regret_formel(T: int, eps: float) -> float:
    """Geschlossene Formel T - (1 - (1 - eps)^T) / eps; bei eps = 0 genau 0."""
    if eps == 0.0:
        return 0.0
    return T - (1.0 - (1.0 - eps) ** T) / eps


def falle_verteilung(T: int, eps: float) -> list:
    """Wahrscheinlichkeit, zum Zeitpunkt t = 0 ... T-1 in der Falle zu sein, durch Fortschreiben der Zustandsverteilung (kein Bezug zur Formel)."""
    kurs, ausgabe = 1.0, []
    for _ in range(T):
        ausgabe.append(1.0 - kurs)
        kurs *= 1.0 - eps
    return ausgabe


def regret_fortgeschrieben(T: int, eps: float) -> float:
    return float(sum(falle_verteilung(T, eps)))


def regret_aufzaehlung(T: int, eps: float) -> float:
    """Aufzählung aller 2^T Folgen von Entscheidungen (falsch = 1) an den T Zeitpunkten; Kosten 1 je Zeitpunkt nach dem ersten Fehler. Nur für kleines T (höchstens 14)."""
    if T > 14:
        raise ValueError("Aufzählung nur bis T = 14")
    gesamt = 0.0
    for folge in itertools.product((0, 1), repeat=T):
        gewicht = 1.0
        for f in folge:
            gewicht *= eps if f else 1.0 - eps
        kosten, in_falle = 0, False
        for f in folge:
            kosten += 1 if in_falle else 0     # zum Zeitpunkt t zählt, ob vorher (Zeitpunkte < t) ein Fehler fiel
            in_falle = in_falle or bool(f)
        gesamt += gewicht * kosten
    return gesamt


def regret_stichprobe(T: int, eps: float, laeufe: int, seed: int) -> float:
    """Mittel über `laeufe` gewürfelte Läufe (SplitMix64); die Streuung ist der Standardfehler dieses Mittels."""
    rng = SplitMix64(seed)
    summe = 0.0
    for _ in range(laeufe):
        in_falle = False
        for _t in range(T):
            summe += 1.0 if in_falle else 0.0
            if not in_falle and rng.random() < eps:
                in_falle = True
    return summe / laeufe


def schranke_ross(T: int, eps: float) -> float:
    """Worst-Case-Schranke T² · ε (Ross und Bagnell 2010; Ross et al. 2011, Theorem 2.1) für Kosten in [0, 1]."""
    return float(T) * T * eps


def verlauf(T: int, eps: float) -> dict:
    """Regret der Kette für jede Länge t = 1 ... T, dazu die Linie T² · ε und die lineare Linie ε · t."""
    ts = np.arange(1, T + 1)
    regret = np.array([regret_formel(int(t), eps) for t in ts])
    return {"t": ts, "regret": regret, "schranke": schranke_ross_reihe(ts, eps), "linear": eps * ts}


def schranke_ross_reihe(ts, eps: float) -> np.ndarray:
    return np.asarray(ts, dtype=float) ** 2 * eps
