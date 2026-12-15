"""Schicht Eigenschaften (ORACLE-PLAYBOOK §5): Aussagen, die für alle Eingaben einer Klasse gelten, an vielen Eingaben geprüft."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import bewertung as B
import kette as K
import vvs_constants as C
import vvs_evaluation as ev
from experte import einhot
from lerner import lerne

SEEDS = range(1, 21)
WURZEL = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("T", [2, 5, 20, 80])
def test_kette_regret_waechst_monoton_in_eps(T):
    werte = [K.regret_formel(T, e) for e in np.linspace(0.0, 1.0, 41)]
    assert all(b >= a - 1e-12 for a, b in zip(werte, werte[1:]))


@pytest.mark.parametrize("eps", [0.001, 0.02, 0.2, 0.9])
def test_kette_regret_waechst_monoton_in_t(eps):
    werte = [K.regret_formel(T, eps) for T in range(1, 120)]
    assert all(b >= a - 1e-12 for a, b in zip(werte, werte[1:]))


def test_kette_regret_je_eps_t2_ist_hoechstens_ein_halb_und_bei_eps_null_ist_der_regret_null():
    for eps in (0.001, 0.01, 0.1, 0.5):
        for T in range(2, 200, 7):
            assert K.regret_formel(T, eps) / (eps * T * T) <= 0.5 + 1e-12
    assert all(K.regret_formel(T, 0.0) == 0.0 for T in (1, 10, 100))


def test_kette_regret_ist_fuer_kleines_eps_t_fast_eps_t_quadrat_halbe_und_fuer_grosses_fast_linear():
    assert K.regret_formel(20, 1e-5) / (1e-5 * 20 * 19 / 2) == pytest.approx(1.0, abs=1e-3)
    assert K.regret_formel(2000, 0.5) == pytest.approx(2000 - 2.0, abs=1e-6)          # T - 1/ε, sobald (1 - ε)^T verschwindet


def test_kette_saettigung_regret_je_eps_t_waechst_nicht_ueber_alle_grenzen():
    """Für ε · T >> 1 sinkt Regret / (ε · T²) gegen 1/(ε T): die Quadratform gilt nur für ε · T unter etwa 1."""
    kleine = K.regret_formel(20, 0.01) / (0.01 * 20 * 20)
    grosse = K.regret_formel(160, 0.05) / (0.05 * 160 * 160)
    assert kleine > 0.4 > 0.15 > grosse


@pytest.mark.parametrize("seed", SEEDS)
def test_besuche_summieren_sich_zu_den_schritten_vor_dem_ziel_und_das_ziel_zaehlt_nicht(seed):
    for lerner in (0, 4, 6):
        a = ev.analysiere(ev.Settings(seed=seed, lerner=lerner, rutschen=10))
        lab = a.inst.lab
        assert a.v.besuche_experte[lab.ziel] == 0.0 and a.v.besuche_lerner[lab.ziel] == 0.0
        assert a.v.schritte_experte == pytest.approx(a.v.besuche_experte.sum()) and a.v.schritte_lerner == pytest.approx(a.v.besuche_lerner.sum())
        assert 0.0 < a.v.schritte_experte <= a.inst.T and 0.0 < a.v.schritte_lerner <= a.inst.T


@pytest.mark.parametrize("seed", SEEDS)
def test_rate_unter_der_verteilung_des_experten_ist_pfadfehler_geteilt_durch_schritte(seed):
    """Zusammenhang zu Stück 1: erwartete Zahl falscher Schritte auf dem Expertenpfad = Rate · Schritte des Experten."""
    for rutschen in (0, 10):
        a = ev.analysiere(ev.Settings(seed=seed, rutschen=rutschen))
        assert a.v.rate_experte * a.v.schritte_experte == pytest.approx(a.v.bew.pfadfehler, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_ohne_rutschen_hat_die_tabelle_keine_verschiebung(seed):
    """Ohne Rutschen und mit einem Lauf sind die Demonstrationen der Expertenpfad: Tabelle und 1-NN wählen dort überall wie der Experte, beide Verteilungen sind gleich."""
    for lerner in (0, 1):
        a = ev.analysiere(ev.Settings(seed=seed, lerner=lerner))
        assert a.v.rate_experte == 0.0 and a.v.rate_lerner == 0.0 and a.v.faktor is None
        assert a.v.besuche_lerner == pytest.approx(a.v.besuche_experte, abs=1e-12) and a.v.bew.regret == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_rate_des_lerners_ist_null_genau_wenn_der_lerner_den_experten_ueberall_besucht_nachahmt(seed):
    a = ev.analysiere(ev.Settings(seed=seed, lerner=4, rutschen=10))
    fehler_ueberall = 1.0 - a.politik[np.arange(a.inst.lab.n_zustaende), a.inst.aktion]
    assert (a.v.rate_lerner <= 1e-12) == bool(np.all(fehler_ueberall[a.v.besuche_lerner > 1e-15] <= 1e-12))


def test_gleicher_zufalls_seed_gleiche_zahlen_in_zwei_prozessen_mit_verschiedenem_hash():
    code = ("import vvs_evaluation as ev; a = ev.analysiere(ev.Settings(seed=7, rutschen=10, lerner=4)); "
            "print(repr((a.v.rate_experte, a.v.rate_lerner, a.v.bew.regret, ev.gang_lerner(0)['regret'])))")
    ausgaben = []
    for hash_seed in ("1", "2"):
        r = subprocess.run([sys.executable, "-c", code], cwd=WURZEL, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONHASHSEED": hash_seed}, timeout=300)
        assert r.returncode == 0, r.stderr
        ausgaben.append(r.stdout.strip())
    assert ausgaben[0] == ausgaben[1]


@pytest.mark.parametrize("einbahn", [False, True])
def test_gang_regret_waechst_monoton_in_eps_und_ist_bei_eps_null_null(einbahn):
    for laenge in (8, 20):
        lab, _a, experte, T, _u = ev._gang_experte(laenge, einbahn)
        werte = [B.rueckgabe(lab, experte, T) - B.rueckgabe(lab, ev.fehlerhafter_experte(experte, e), T) for e in (0.0, 0.01, 0.03, 0.1, 0.3)]
        assert werte[0] == pytest.approx(0.0, abs=1e-9) and all(b >= a - 1e-9 for a, b in zip(werte, werte[1:]))


@pytest.mark.parametrize("eps", [0.5, 1.0, 3.0, 10.0])
def test_einbahn_kostet_mindestens_so_viel_wie_sackgasse(eps):
    for s, e in zip(ev.gang_reihe(False, eps), ev.gang_reihe(True, eps)):
        assert e["regret"] >= s["regret"] - 1e-9 and e["u"] >= s["u"] - 1e-9


def test_u_ist_ohne_rutschen_in_allen_40_festen_labyrinthen_gleich_11():
    """Die Abweichung vom kürzesten Weg kostet im Labyrinth ohne Rutschen höchstens 11: ein Schritt -1 statt +9 und ein Schritt zurück (Handrechnung im Gang aus vier Feldern)."""
    assert {round(ev.verschiebung(inst.lab, inst.experte, inst.aktion, inst.experte, inst.T).u, 9) for _s, inst in ev.feste_instanzen(10, 22, 0)} == {11.0}
