"""Orakel (ORACLE-PLAYBOOK §5): jede Zahl der Demo gegen ein Verfahren, das den Weg der Demo nicht benutzt."""

import math

import numpy as np
import pytest

import bewertung as B
import kette as K
import vvs_evaluation as ev
from experte import GAMMA, einhot, experten_politik, q_werte, value_iteration
from gang import baue_gang
from labyrinth import aus_waenden, lauf, neues_labyrinth
from lerner import lerne
from vvs_rng import SplitMix64


# --- Kette: vier Wege zur selben Zahl -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 12])
@pytest.mark.parametrize("eps", [0.01, 0.1, 0.3, 0.7])
def test_kette_formel_gegen_fortschreibung_gegen_aufzaehlung(T, eps):
    formel = K.regret_formel(T, eps)
    assert K.regret_fortgeschrieben(T, eps) == pytest.approx(formel, abs=1e-10)
    assert K.regret_aufzaehlung(T, eps) == pytest.approx(formel, abs=1e-10)


@pytest.mark.parametrize("T,eps", [(10, 0.05), (20, 0.1), (6, 0.3)])
def test_kette_formel_gegen_stichprobe_mit_toleranz_aus_dem_standardfehler(T, eps):
    n = 40000
    rng = SplitMix64(7)
    kosten = []
    for _ in range(n):
        in_falle, summe = False, 0
        for _t in range(T):
            summe += 1 if in_falle else 0
            if not in_falle and rng.random() < eps:
                in_falle = True
        kosten.append(summe)
    schaetzung = float(np.mean(kosten))
    standardfehler = float(np.std(kosten, ddof=1)) / math.sqrt(n)
    assert abs(schaetzung - K.regret_formel(T, eps)) < 4.5 * standardfehler
    assert abs(K.regret_stichprobe(T, eps, n, 11) - K.regret_formel(T, eps)) < 4.5 * standardfehler


def test_kette_aufzaehlung_lehnt_grosses_t_ab():
    with pytest.raises(ValueError):
        K.regret_aufzaehlung(15, 0.1)


# --- Verteilungen und Besuche -------------------------------------------------------------------------------------------------------------

def test_jede_besuchsverteilung_summiert_je_zeitpunkt_zu_eins():
    inst = ev.baue_instanz(8, 22, 5, 10)
    politik = lerne(inst.lab, ev.demonstrationen(inst, 5, 1), "Baum", 3)
    for pol in (politik, inst.experte, np.full((inst.lab.n_zustaende, 4), 0.25)):
        for d in B.verteilungen(inst.lab, pol, inst.T):
            assert d.sum() == pytest.approx(1.0, abs=1e-9) and d.min() >= -1e-15


def _besuche_aufgezaehlt(lab, politik, T):
    """Erwartete Besuche je Zustand (t < T, ohne Ziel) durch Aufzählung aller Pfade mit ihren Wahrscheinlichkeiten (Rekursion über die Zeit, ohne Matrizen)."""
    besuche = np.zeros(lab.n_zustaende)

    def gehe(s, t, gewicht):
        if t == T:
            return
        if s != lab.ziel:
            besuche[s] += gewicht
        for a in range(4):
            if politik[s, a] == 0.0:
                continue
            for z in range(lab.n_zustaende):
                if lab.P[s, a, z] > 0.0:
                    gehe(z, t + 1, gewicht * politik[s, a] * lab.P[s, a, z])

    gehe(lab.start, 0, 1.0)
    return besuche


def test_schritte_vor_dem_ziel_gegen_aufzaehlung_im_mini_labyrinth():
    lab = aus_waenden(np.zeros((1, 4), dtype=bool), 0.2)
    politik = np.array([[0.1, 0.6, 0.1, 0.2], [0.25, 0.25, 0.25, 0.25], [0.0, 0.7, 0.0, 0.3], [0.25, 0.25, 0.25, 0.25]])
    T = 5
    assert B.vor_dem_ziel(lab, politik, T) == pytest.approx(_besuche_aufgezaehlt(lab, politik, T), abs=1e-12)


def test_besuche_gegen_aufzaehlung_im_gang_mit_stichgang():
    lab = baue_gang(5, 0.1, True, tiefe=1, abstand=2)
    politik = ev.fehlerhafter_experte(einhot(experten_politik(lab)), 0.2)
    T = 5
    assert B.vor_dem_ziel(lab, politik, T) == pytest.approx(_besuche_aufgezaehlt(lab, politik, T), abs=1e-12)


# --- Fehlerraten gegen eine Auszählung aus simulierten Läufen ---------------------------------------------------------------------------

def _rate_simuliert(lab, bewegt, bewertet, aktion, T, laeufe, seed):
    """Läufe nach der Politik `bewegt`; in jedem Schritt vor dem Ziel wird gewürfelt, was die Politik `bewertet` hier wählen würde, und gezählt, ob das vom Experten abweicht."""
    rng = SplitMix64(seed)
    fehler = schritte = 0
    for _ in range(laeufe):
        s = lab.start
        for _t in range(T):
            if s == lab.ziel:
                break
            schritte += 1
            fehler += 1 if rng.choice(bewertet[s]) != aktion[s] else 0
            s = rng.choice(lab.P[s, rng.choice(bewegt[s])])
    return fehler / schritte, schritte / laeufe


@pytest.mark.parametrize("lerner", ["Tabelle", "Baum"])
def test_fehlerraten_und_schritte_gegen_simulation_mit_rutschen(lerner):
    inst = ev.baue_instanz(7, 20, 3, 10)
    politik = lerne(inst.lab, ev.demonstrationen(inst, 3, 1), lerner, 3)
    v = ev.verschiebung(inst.lab, politik, inst.aktion, inst.experte, inst.T)
    r_e, s_e = _rate_simuliert(inst.lab, inst.experte, politik, inst.aktion, inst.T, 3000, 21)
    r_l, s_l = _rate_simuliert(inst.lab, politik, politik, inst.aktion, inst.T, 3000, 22)
    assert abs(r_e - v.rate_experte) < 0.02 and abs(r_l - v.rate_lerner) < 0.02
    assert abs(s_e - v.schritte_experte) < 0.6 and abs(s_l - v.schritte_lerner) < 0.06 * inst.T


# --- Rückgabe und Regret gegen eine Rückwärtsrechnung ------------------------------------------------------------------------------------

def _rueckgabe_rueckwaerts(lab, politik, T):
    """J_T(π) = V_T(Start) mit V_0 = 0 und V_(k+1)(s) = Summe_a π(a|s) [R(s,a) + Summe_t P(t|s,a) V_k(t)] (rückwärts über die Restlänge statt vorwärts über Verteilungen)."""
    V = np.zeros(lab.n_zustaende)
    for _ in range(T):
        V = (politik * (lab.R + lab.P @ V)).sum(axis=1)
    return float(V[lab.start])


@pytest.mark.parametrize("einbahn", [False, True])
def test_regret_im_gang_gegen_rueckwaertsrechnung(einbahn):
    lab = baue_gang(12, 0.05, einbahn)
    T = 6 * 12
    experte = einhot(experten_politik(lab))
    lerner = ev.fehlerhafter_experte(experte, 0.03)
    regret = B.rueckgabe(lab, experte, T) - B.rueckgabe(lab, lerner, T)
    assert regret == pytest.approx(_rueckgabe_rueckwaerts(lab, experte, T) - _rueckgabe_rueckwaerts(lab, lerner, T), abs=1e-9)


def test_regret_im_labyrinth_gegen_rueckwaertsrechnung():
    inst = ev.baue_instanz(8, 25, 9, 10)
    politik = lerne(inst.lab, ev.demonstrationen(inst, 9, 1), "1-NN", 0)
    v = ev.verschiebung(inst.lab, politik, inst.aktion, inst.experte, inst.T)
    erwartet = _rueckgabe_rueckwaerts(inst.lab, inst.experte, inst.T) - _rueckgabe_rueckwaerts(inst.lab, politik, inst.T)
    assert v.bew.regret == pytest.approx(erwartet, abs=1e-9)


# --- Experte im neuen Vehikel (Gang) gegen Policy Iteration -------------------------------------------------------------------------------

@pytest.mark.parametrize("einbahn", [False, True])
def test_experte_im_gang_gegen_policy_iteration(einbahn):
    lab = baue_gang(8, 0.05, einbahn)
    V, politik, _ = value_iteration(lab.P, lab.R)
    S = lab.n_zustaende
    pi = np.zeros(S, dtype=int)
    for _ in range(100):
        Ppi = lab.P[np.arange(S), pi]
        rpi = lab.R[np.arange(S), pi]
        Vpi = np.linalg.solve(np.eye(S) - GAMMA * Ppi, rpi)
        neu = np.argmax(q_werte(lab.P, lab.R, Vpi) >= q_werte(lab.P, lab.R, Vpi).max(axis=1, keepdims=True) - 1e-6, axis=1)
        if np.array_equal(neu, pi):
            break
        pi = neu
    assert Vpi == pytest.approx(V, abs=1e-6)
    assert np.array_equal(pi, politik)
