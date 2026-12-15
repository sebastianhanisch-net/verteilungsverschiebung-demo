"""Handrechnungen (DEMO-PLAYBOOK §1b): jede Einheit an einer Instanz, die man von Hand lösen kann."""

import numpy as np
import pytest

import bewertung as B
import kette as K
import vvs_evaluation as ev
from experte import einhot
from gang import baue_gang, stichgang_zustaende
from labyrinth import NORD, OST, SUED, WEST


def test_kette_handbeispiel_t3_eps_01():
    """T = 3, ε = 0,1: in der Falle zu den Zeitpunkten 0, 1, 2 mit 0, 0,1, 0,19; Regret 0,29; Schranke T² ε = 0,9 (hält, um den Faktor 3,1 zu groß)."""
    assert K.falle_verteilung(3, 0.1) == pytest.approx([0.0, 0.1, 0.19], abs=1e-12)
    assert K.regret_formel(3, 0.1) == pytest.approx(0.29, abs=1e-12)
    assert K.regret_fortgeschrieben(3, 0.1) == pytest.approx(0.29, abs=1e-12)
    assert K.regret_aufzaehlung(3, 0.1) == pytest.approx(0.29, abs=1e-12)
    assert K.schranke_ross(3, 0.1) == pytest.approx(0.9, abs=1e-12)
    assert K.schranke_ross(3, 0.1) / K.regret_formel(3, 0.1) == pytest.approx(3.10, abs=5e-3)


def test_kette_eps_null_und_eins():
    assert K.regret_formel(10, 0.0) == 0.0
    assert K.regret_formel(10, 1.0) == pytest.approx(9.0, abs=1e-12)     # ε = 1: nach dem ersten Schritt immer in der Falle, T - 1 Zeitpunkte kosten 1


def test_gang_aus_vier_feldern_verschiebung_von_hand(gang):
    """1 x 4 Felder, ohne Rutschen, T = 4. Experte: Osten, Osten, Osten (Schritte vor dem Ziel auf Feld 0, 1, 2). Lerner: nur auf Feld 1 nach Westen.
    Experte: Fehlerrate 0 / 3 Felder mit Fehler = 1/3; Lerner: Besuche 0, 1, 0, 1 = je zweimal auf Feld 0 und 1, Fehler nur auf Feld 1: 2/4 = 1/2. Schritte vor dem Ziel 3 gegen 4."""
    experte = np.full(4, OST)
    pol = einhot(experte)
    lerner = pol.copy()
    lerner[1] = einhot(np.array([WEST]))[0]
    v = ev.verschiebung(gang, lerner, experte, pol, 4)
    assert v.rate_experte == pytest.approx(1.0 / 3.0, abs=1e-12) and v.rate_lerner == pytest.approx(0.5, abs=1e-12)
    assert v.faktor == pytest.approx(1.5, abs=1e-12)
    assert v.schritte_experte == pytest.approx(3.0) and v.schritte_lerner == pytest.approx(4.0)
    assert v.bew.regret == pytest.approx(11.0, abs=1e-12)      # Experte +7, Lerner -4


def test_gang_ohne_fehler_hat_faktor_none(gang):
    experte = np.full(4, OST)
    pol = einhot(experte)
    v = ev.verschiebung(gang, pol, experte, pol, 4)
    assert v.rate_experte == 0.0 and v.rate_lerner == 0.0 and v.faktor is None and v.bew.regret == pytest.approx(0.0, abs=1e-12)


def test_gang_aufbau_zahl_der_zustaende_wie_in_der_messreihe():
    """Länge 8: Stichgang bei Spalte 4 (14 Zustände); Länge 20: Stichgänge bei 4, 8, 12, 16 (44); Länge 80: 19 Stichgänge (194)."""
    assert [baue_gang(n, 0.05, False).n_zustaende for n in (8, 20, 80)] == [14, 44, 194]


def test_sackgasse_hat_rueckweg_einbahn_nicht(mini_gang_sackgasse, mini_gang_einbahn):
    """Mini-Gang: Länge 5, ein Stichgang der Tiefe 1 bei Spalte 2. Aus dem Stichgang führt Süden zurück (Sackgasse) bzw. nicht (Einbahn)."""
    for lab, zurueck in ((mini_gang_sackgasse, True), (mini_gang_einbahn, False)):
        stich = lab.zustand((0, 2))
        haupt = lab.zustand((1, 2))
        assert (lab.P[stich, SUED, haupt] == 1.0) == zurueck
        assert (lab.P[stich, SUED, stich] == 1.0) == (not zurueck)
        assert lab.P[haupt, NORD, stich] == 1.0                   # hinein geht es in beiden Gängen
        assert lab.n_zustaende == 6 and lab.R[stich, NORD] == -1.0


def test_stichgang_zustaende_markiert_nur_die_stichgaenge(mini_gang_sackgasse):
    innen = stichgang_zustaende(mini_gang_sackgasse)
    assert innen.sum() == 1 and innen[mini_gang_sackgasse.zustand((0, 2))]


def test_fehlerhafter_experte_summiert_zu_eins():
    pol = einhot(np.array([OST, NORD, SUED]))
    f = ev.fehlerhafter_experte(pol, 0.12)
    assert f.sum(axis=1) == pytest.approx([1.0, 1.0, 1.0], abs=1e-12) and f[0, OST] == pytest.approx(0.88)
    assert f[0, NORD] == pytest.approx(0.04)


def test_u_im_gang_aus_vier_feldern_ist_11(gang):
    """Rest-Ertrag des Experten von Hand: bei k = 2 Restschritten auf Feld 2 ist V = 9, Westen kostet -1 + V_1(1) = -2, Lücke 11; bei k = 3 auf Feld 1 acht gegen -3, Lücke 11."""
    assert B.u_experte(gang, einhot(np.full(4, OST)), 4) == pytest.approx(11.0, abs=1e-12)
