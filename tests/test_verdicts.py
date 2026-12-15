"""Verdikte sind reine Funktionen (Art, Text): jede Verzweigung mit einer Eingabe, deren Ausgang man von Hand kennt."""

import numpy as np
import pytest

import bewertung as B
import vvs_evaluation as ev


def _v(rate_e, rate_l, s_e, s_l, regret):
    bew = B.Bewertung(-8.0, -8.0 - regret, regret, 1.0, 0.0)
    return ev.Verschiebung(np.zeros(3), np.zeros(3), rate_e, rate_l, s_e, s_l, bew, 0.1, 11.0, 100.0)


def test_verdikt_ohne_verschiebung_ist_erfolg():
    kind, text = ev.verdict_verschiebung("Tabelle", _v(0.0, 0.0, 18.0, 18.0, 0.0), 0)
    assert kind == "success" and "keine Verschiebung" in text and "0,00" in text


def test_verdikt_mit_verschiebung_nennt_beide_raten_den_faktor_und_die_schritte():
    kind, text = ev.verdict_verschiebung("Baum, Tiefe 3", _v(0.05, 0.5, 18.0, 66.0, 72.0), 0)
    assert kind == "warning" and "5,0 %" in text and "50,0 %" in text and "das 10,0-Fache" in text and "18,0" in text and "66,0" in text and "72,00" in text


def test_verdikt_mit_kleinem_regret_ist_info():
    kind, _ = ev.verdict_verschiebung("Tabelle", _v(0.1, 0.2, 20.0, 30.0, 2.0), 10)
    assert kind == "info"


def test_verdikt_ohne_fehler_des_experten_nennt_den_faktor_nicht_definiert():
    kind, text = ev.verdict_verschiebung("Tabelle", _v(0.0, 0.3, 20.0, 30.0, 6.0), 10)
    assert "nicht definiert" in text and kind == "warning"


def test_verdikt_raten_beide_aeste():
    zeilen = [{"seed": 1, "rate_experte": 0.1, "rate_lerner": 0.4, "schritte_experte": 18.0, "schritte_lerner": 40.0, "regret": 3.0},
              {"seed": 2, "rate_experte": 0.0, "rate_lerner": 0.0, "schritte_experte": 18.0, "schritte_lerner": 18.0, "regret": 0.0}]
    kind, text = ev.verdict_raten(zeilen, "Baum, Tiefe 3", 1, 0)
    assert kind == "info" and "das 4,0-Fache" in text and "In 1 von 2 Labyrinthen" in text and "5,0 %" in text and "20,0 %" in text
    nullen = [{**zeilen[1]}] * 2
    kind, text = ev.verdict_raten(nullen, "Tabelle", 1, 0)
    assert kind == "success" and "Faktor nicht definiert" in text and "In 0 von 2 Labyrinthen" in text


def test_verdikt_kette_unter_und_ueber_eins():
    kind, kurz = ev.verdict_kette(ev.kette_zeile(20, 1.0))
    assert kind == "info" and "unter 1" in kurz and "1,79" in kurz and "4,00" in kurz
    _, lang = ev.verdict_kette(ev.kette_zeile(200, 4.0))
    assert "mindestens 3" in lang and "sehr locker" in lang and "175,01" in lang and "fast sicher" not in lang
    # ε · T zwischen 1 und 3 (hier genau 1 und 2): wahrscheinlich, nicht sicher; weder quadratisch noch linear
    for T, eps in ((100, 1.0), (40, 5.0)):
        _, mitte = ev.verdict_kette(ev.kette_zeile(T, eps))
        assert "zwischen 1 und 3" in mitte and "noch nicht linear" in mitte and "sehr locker" not in mitte


def test_verdikt_gang_sackgasse_und_einbahn():
    kind, text = ev.verdict_gang(False, ev.gang_reihe(False, 1.0), 1.0)
    assert kind == "info" and "gutmachen" in text and "0,21" in text and "0,25" in text
    kind, text = ev.verdict_gang(True, ev.gang_reihe(True, 1.0), 1.0)
    assert kind == "warning" and "nicht mehr gutmachen" in text and "0,54" in text and "3,42" in text


def test_verdikt_gang_lerner_nennt_jeden_lerner():
    zeilen = [ev.gang_lerner(i) for i in (0, 1, 6)]
    kind, text = ev.verdict_gang_lerner(zeilen)
    assert kind == "info" and all(n in text for n in ("Tabelle", "1-NN", "Baum, Tiefe 5")) and "nan" not in text and "Sackgasse" in text


def test_zahlformate():
    assert ev.prozent(0.05555) == "5,6 %" and ev.zahl(72.0) == "72,00" and ev.zahl(3.14159, 3) == "3,142"
