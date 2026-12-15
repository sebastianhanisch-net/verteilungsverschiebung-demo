"""Schicht Literatur (ORACLE-PLAYBOOK §5): die Sätze von Ross und Bagnell (2010) und Ross, Gordon und Bagnell (2011) an den Instanzen der Demo.

* Theorem 2.1 (Ross et al. 2011, Abschnitt 2.1): Kosten in [0, 1] je Schritt, ε = mittlerer Fehler je Schritt unter der Verteilung des Experten: J(π) <= J(π*) + T² ε.
* Theorem 2.2 (Abschnitt 2.2): ε unter der eigenen Verteilung des Lerners: J(π) <= J(π*) + u T ε.
Die Theoremnummern stammen aus der arXiv-Fassung (1011.0686). Die Prüfung zeigt, dass die Schranken an diesen Instanzen halten, nicht, dass die Sätze bewiesen sind."""

import numpy as np
import pytest

import kette as K
import vvs_evaluation as ev
from lerner import lerne

TABELLE, NN, BAUM3, BAUM5 = 0, 1, 4, 6
EPSILONS = (0.001, 0.01, 0.05, 0.1, 0.3, 0.7, 1.0)
LAENGEN = (1, 2, 3, 5, 10, 20, 40, 80, 160)


@pytest.mark.parametrize("eps", EPSILONS)
def test_theorem_2_1_in_der_kette_und_die_schaerfere_form(eps):
    for T in LAENGEN:
        regret = K.regret_formel(T, eps)
        assert regret <= K.schranke_ross(T, eps) + 1e-12
        assert regret <= eps * T * (T - 1) / 2.0 + 1e-9            # die Zeile unter der Schranke: Summe von (1 - (1 - eps)^t) <= Summe von t eps


def test_theorem_2_2_im_labyrinth_in_320_faellen():
    """40 Labyrinthe x Rutschen 0 und 10 % x Tabelle, 1-NN, Baum Tiefe 3 und 5, ein Lauf: Regret <= u · T · ε (ε unter der eigenen Verteilung)."""
    gezaehlt = 0
    mit_regret = 0
    for rutschen in (0, 10):
        for seed, inst in ev.feste_instanzen(10, 22, rutschen):
            u = None
            for lerner in (TABELLE, NN, BAUM3, BAUM5):
                s = ev.Settings(lerner=lerner)
                politik = lerne(inst.lab, ev.demonstrationen(inst, seed, 1), s.art, s.tiefe)
                v = ev.verschiebung(inst.lab, politik, inst.aktion, inst.experte, inst.T, u)
                u = v.u
                assert v.bew.regret <= v.schranke + 1e-9, (rutschen, seed, lerner)
                gezaehlt += 1
                mit_regret += v.bew.regret > 1e-9
    assert gezaehlt == 320
    assert mit_regret == 204   # die übrigen 116 sind der Fall 0 ≤ 0 (Regret und ε exakt 0)


@pytest.mark.parametrize("einbahn", [False, True])
@pytest.mark.parametrize("eps", [0.01, 0.05, 0.2])
def test_theorem_2_2_im_gang_fuer_den_experten_mit_fehlerrate(einbahn, eps):
    """Lerner = Experte mit Fehlerrate eps in jedem Feld: ε unter der eigenen Verteilung ist genau eps (das Ziel zählt als fehlerfrei, gemittelt über T Schritte, also höchstens eps)."""
    import bewertung as B
    for laenge in ev.C.GANG_LAENGEN[:4]:
        lab, aktion, experte, T, u = ev._gang_experte(laenge, einbahn)
        lerner = ev.fehlerhafter_experte(experte, eps)
        regret = B.rueckgabe(lab, experte, T) - B.rueckgabe(lab, lerner, T)
        assert B.fehler_je_schritt(lab, lerner, aktion, T) <= eps + 1e-12
        assert regret <= u * T * B.fehler_je_schritt(lab, lerner, aktion, T) + 1e-9


@pytest.mark.parametrize("lerner", ev.C.GANG_LERNER)
def test_theorem_2_2_im_gang_fuer_gelernte_lerner_in_jedem_der_40_seeds(lerner):
    from gang import baue_gang  # noqa: F401  (der Gang selbst kommt aus ev._gang_experte)
    from labyrinth import lauf
    from vvs_rng import SplitMix64
    lab, aktion, experte, T, u = ev._gang_experte(ev.C.GANG_LERNER_LAENGE, False)
    s = ev.Settings(lerner=lerner)
    for seed in ev.C.SWEEP_SEEDS:
        rng = SplitMix64(seed + ev.C.DEMO_SEED_VERSATZ)
        daten = []
        for _ in range(ev.C.GANG_LERNER_LAEUFE):
            daten += lauf(lab, experte, T, rng)
        v = ev.verschiebung(lab, lerne(lab, daten, s.art, s.tiefe), aktion, experte, T, u)
        assert v.bew.regret <= v.schranke + 1e-9, seed
