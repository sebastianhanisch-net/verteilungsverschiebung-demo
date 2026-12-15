"""Randfälle (DEMO-PLAYBOOK §1d): kleinste und größte Werte aller Regler, kein NaN, kein Fehler."""

import itertools
import math

import pytest

import kette as K
import vvs_constants as C
import vvs_evaluation as ev


@pytest.mark.parametrize("groesse,regal,rutschen,lerner,laeufe", list(itertools.product((6, 12), (10, 35), (0, 20), (0, 9), (1, 11))))
def test_alle_ecken_des_labyrinth_reglerraums_geben_endliche_zahlen(groesse, regal, rutschen, lerner, laeufe):
    a = ev.analysiere(ev.Settings(groesse, regal, 1, rutschen, laeufe, lerner))
    v = a.v
    for x in (v.rate_experte, v.rate_lerner, v.schritte_experte, v.schritte_lerner, v.bew.regret, v.u, v.schranke):
        assert math.isfinite(x)
    assert 0.0 <= v.rate_experte <= 1.0 and 0.0 <= v.rate_lerner <= 1.0 and v.bew.regret >= -1e-9
    assert v.faktor is None or math.isfinite(v.faktor)


@pytest.mark.parametrize("T,eps", [(C.KETTE_MIN, C.EPS_MIN), (C.KETTE_MIN, C.EPS_MAX), (C.KETTE_MAX, C.EPS_MIN), (C.KETTE_MAX, C.EPS_MAX)])
def test_kette_an_den_reglergrenzen(T, eps):
    z = ev.kette_zeile(T, eps)
    assert all(math.isfinite(x) for x in z.values()) and 0.0 <= z["regret"] <= z["schranke"] and z["regret_je_eps_T2"] <= 0.5 + 1e-12
    assert len(K.verlauf(T, z["eps"])["t"]) == T


@pytest.mark.parametrize("einbahn", [False, True])
@pytest.mark.parametrize("eps", [C.EPS_MIN, C.EPS_MAX])
def test_gang_reihe_an_den_grenzen_von_eps(einbahn, eps):
    for z in ev.gang_reihe(einbahn, eps):
        assert all(math.isfinite(x) for x in z.values()) and z["regret"] >= -1e-9


def test_fester_labyrinth_satz_kleinstes_und_groesstes_raster_ohne_fehler():
    for g in (C.GROESSE_MIN, C.GROESSE_MAX):
        zeilen = ev.raten_streuung(ev.feste_instanzen(g, C.REGAL_MAX, C.RUTSCHEN_MAX)[:5], 4, 1)
        assert all(math.isfinite(z["regret"]) and math.isfinite(z["rate_lerner"]) for z in zeilen)


def test_zusammenfassung_ohne_fehler_des_experten_hat_keinen_faktor():
    z = ev.zusammenfassung([{"rate_experte": 0.0, "rate_lerner": 0.0, "schritte_experte": 18.0, "schritte_lerner": 18.0, "regret": 0.0}] * 3)
    assert z["faktor"] is None and z["ohne_fehler_beim_experten"] == 3 and z["lerner_hoeher"] == 0


def test_verhaeltnis_bei_rate_null_ist_none_sonst_der_quotient():
    assert ev.verhaeltnis(0.5, 0.0) is None and ev.verhaeltnis(0.5, 0.25) == pytest.approx(2.0)
