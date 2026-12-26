"""Jede Zahl der README (Abschnitt „Befunde“) wird hier nachgerechnet, mit denselben Funktionen wie in der App (`vvs_evaluation`).

Messbasis, wenn nichts anderes steht: 40 feste Labyrinthe (10 x 10, 22 % Regale, Zufalls-Seeds 100000 bis 100039), ein Lauf des Experten. Zur Stabilität dienen zwei weitere
Mengen von je 40 Labyrinthen (Seeds 200000 bis 200039 und 300000 bis 300039). Zählungen sind exakt, Raten und Faktoren in der in der README gedruckten Genauigkeit."""

from functools import lru_cache
from pathlib import Path

import pytest

import kette as K
import vvs_constants as C
import vvs_evaluation as ev

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
BASEN = (100000, 200000, 300000)
TABELLE, NN, BAUM3, BAUM5 = 0, 1, 4, 6


@lru_cache(maxsize=None)
def menge(basis: int, rutschen: int):
    return tuple((s, ev.baue_instanz(10, 22, s, rutschen)) for s in range(basis, basis + 40))


@lru_cache(maxsize=None)
def zus(basis: int, rutschen: int, lerner: int):
    return ev.zusammenfassung(ev.raten_streuung(list(menge(basis, rutschen)), lerner, 1))


def text(z):
    """Rate des Experten, eigene Rate (in %), Faktor, Schritte vor dem Ziel, in der Schreibweise der README."""
    return (ev.prozent(z["rate_experte"]), ev.prozent(z["rate_lerner"]), None if z["faktor"] is None else ev.zahl(z["faktor"], 1),
            ev.zahl(z["schritte_experte"], 1), ev.zahl(z["schritte_lerner"], 1))


def test_standardfall_ein_fehler_auf_dem_pfad_macht_aus_5_6_prozent_98_8_prozent():
    """Baum Tiefe 3, ein Lauf, ohne Rutschen, Seed 1: ein falscher von 18 Schritten (1/18), der Lerner steckt fest: 80 Schritte, Regret 72,00, Schranke u · T · ε = 869."""
    v = ev.analysiere(ev.Settings()).v
    assert v.rate_experte == pytest.approx(1.0 / 18.0, abs=1e-12) and v.rate_lerner == pytest.approx(0.9875, abs=1e-12)
    assert (ev.prozent(v.rate_experte), ev.prozent(v.rate_lerner), ev.zahl(v.faktor, 1)) == ("5,6 %", "98,8 %", "17,8")
    assert v.schritte_experte == pytest.approx(18.0) and v.schritte_lerner == pytest.approx(80.0)
    assert v.bew.regret == pytest.approx(72.0, abs=5e-3) and v.u == pytest.approx(11.0, abs=1e-9) and v.schranke == pytest.approx(869.0, abs=0.5)


def test_ohne_rutschen_tabelle_und_1nn_haben_keine_verschiebung_baeume_schon():
    erwartet = {BAUM3: ("9,0 %", "71,0 %", "7,9", "18,2", "66,0"), BAUM5: ("2,3 %", "28,6 %", "12,4", "18,2", "38,2")}
    for lerner in (TABELLE, NN):
        assert text(zus(100000, 0, lerner)) == ("0,0 %", "0,0 %", None, "18,2", "18,2")
        assert zus(100000, 0, lerner)["ohne_fehler_beim_experten"] == 40
    for lerner, wert in erwartet.items():
        assert text(zus(100000, 0, lerner)) == wert, lerner
    assert (zus(100000, 0, BAUM3)["lerner_hoeher"], zus(100000, 0, BAUM5)["lerner_hoeher"]) == (32, 14)
    assert (zus(100000, 0, BAUM3)["ohne_fehler_beim_experten"], zus(100000, 0, BAUM5)["ohne_fehler_beim_experten"]) == (8, 26)


def test_ohne_rutschen_faktor_in_den_weiteren_mengen():
    assert [ev.zahl(zus(b, 0, BAUM3)["faktor"], 1) for b in BASEN] == ["7,9", "6,8", "8,2"]
    assert [ev.zahl(zus(b, 0, BAUM5)["faktor"], 1) for b in BASEN] == ["12,4", "10,0", "8,8"]


def test_mit_rutschen_alle_vier_lerner():
    erwartet = {TABELLE: ("9,7 %", "24,9 %", "2,6", "20,4", "30,9"), NN: ("5,5 %", "36,8 %", "6,7", "20,4", "32,2"),
                BAUM3: ("17,8 %", "72,0 %", "4,1", "20,4", "60,6"), BAUM5: ("7,9 %", "41,0 %", "5,2", "20,4", "36,1")}
    for lerner, wert in erwartet.items():
        assert text(zus(100000, 10, lerner)) == wert, lerner
    assert [zus(100000, 10, l)["lerner_hoeher"] for l in (TABELLE, NN, BAUM3, BAUM5)] == [40, 40, 40, 39]


def test_mit_rutschen_faktor_in_den_weiteren_mengen():
    assert [[ev.zahl(zus(b, 10, l)["faktor"], 1) for b in BASEN] for l in (TABELLE, NN, BAUM3, BAUM5)] == [["2,6", "2,2", "2,3"], ["6,7", "5,0", "7,5"], ["4,1", "3,9", "4,8"], ["5,2", "4,3", "5,7"]]


def test_mit_rutschen_mehr_laeufe_zeigen_mehr_verschiedene_felder():
    inst = menge(100000, 10)
    mittel = {n: sum(len({s for s, _ in ev.demonstrationen(i, sd, n)}) for sd, i in inst) / len(inst) for n in (1, 11)}
    erreichbar = sum(i.lab.n_zustaende for _sd, i in inst) / len(inst)
    assert ev.zahl(mittel[1], 1) == "18,7" and 30.9 < mittel[11] < 31.0 and ev.zahl(erreichbar, 1) == "77,7"


@pytest.mark.parametrize("T,eps,regret,je", [(20, 1.0, "1,79", "0,448"), (40, 1.0, "6,90", "0,431"), (80, 1.0, "24,75", "0,387"), (160, 1.0, "80,03", "0,313"),
                                             (10, 5.0, "1,97", "0,395"), (20, 5.0, "7,17", "0,358"), (80, 5.0, "60,33", "0,189"), (160, 5.0, "140,01", "0,109"),
                                             (200, 4.0, "175,01", "0,109")])
def test_kette_regret_und_regret_je_eps_t2(T, eps, regret, je):
    z = ev.kette_zeile(T, eps)
    assert (ev.zahl(z["regret"]), ev.zahl(z["regret_je_eps_T2"], 3)) == (regret, je)


def test_kette_schranke_der_lange_kette():
    assert ev.zahl(ev.kette_zeile(200, 4.0)["schranke"]) == "1600,00" and ev.zahl(ev.kette_zeile(40, 1.0)["schranke"]) == "16,00"


def test_gang_sackgasse_regret_je_eps_t_bleibt_bei_etwa_einem_viertel():
    r1 = ev.gang_reihe(False, 1.0)
    r3 = ev.gang_reihe(False, 3.0)
    assert [ev.zahl(z["je_eps_T"], 3) for z in r1] == ["0,208", "0,224", "0,236", "0,243", "0,247", "0,250"]
    assert [ev.zahl(z["je_eps_T"], 3) for z in r3] == ["0,214", "0,230", "0,243", "0,250", "0,254", "0,257"]
    assert [z["T"] for z in r1] == [48, 72, 120, 192, 288, 480]
    assert ev.zahl(r1[0]["regret"], 3) == "0,100" and ev.zahl(r1[-1]["regret"], 3) == "1,199"
    assert [ev.zahl(z["u_je_T"], 2) for z in r1] == ["0,22", "0,15", "0,09", "0,05", "0,04", "0,02"] and {round(z["u"], 2) for z in r1} == {10.45}


def test_gang_einbahn_regret_je_eps_t_waechst_mit_t():
    r1 = ev.gang_reihe(True, 1.0)
    r3 = ev.gang_reihe(True, 3.0)
    assert [ev.zahl(z["je_eps_T"], 3) for z in r1] == ["0,540", "0,830", "1,321", "1,934", "2,579", "3,419"]
    assert [ev.zahl(z["je_eps_T"], 3) for z in r3] == ["0,551", "0,842", "1,332", "1,928", "2,535", "3,268"]
    assert ev.zahl(r1[0]["regret"], 3) == "0,259" and ev.zahl(r1[-1]["regret"], 3) == "16,413"
    assert [ev.zahl(z["u"], 1) for z in r1] == ["50,8", "73,0", "117,4", "184,0", "272,8", "450,4"]
    assert [ev.zahl(z["u_je_T"], 2) for z in r1] == ["1,06", "1,01", "0,98", "0,96", "0,95", "0,94"]


def test_gelernte_lerner_in_der_sackgasse_grosse_verschiebung_kleiner_regret():
    erwartet = {TABELLE: ("0,4 %", "6,4 %", "17,1", "1,79", "1,96", "1,6 %"), NN: ("0,5 %", "20,9 %", "41,6", "5,16", "5,64", "4,4 %"),
                BAUM5: ("0,4 %", "15,2 %", "40,9", "3,81", "5,64", "3,3 %")}
    for lerner, wert in erwartet.items():
        g = ev.gang_lerner(lerner)
        assert (ev.prozent(g["rate_experte"]), ev.prozent(g["rate_lerner"]), ev.zahl(g["faktor"], 1), ev.zahl(g["regret"]), ev.zahl(g["regret_max"]), ev.prozent(g["zeit_stichgang"])) == wert, lerner
    g = ev.gang_lerner(TABELLE)
    assert ev.zahl(g["rueckgabe_experte"]) == "-10,11" and g["T"] == 120 and g["n"] == 40 and round(g["u"], 2) == 10.45


def test_mit_rutschen_mehr_laeufe_senken_regret_und_rate_aber_nicht_den_faktor():
    inst = list(menge(100000, 10))
    eins = ev.zusammenfassung(ev.raten_streuung(inst, TABELLE, 1))
    elf = ev.zusammenfassung(ev.raten_streuung(inst, TABELLE, 11))
    assert (ev.zahl(eins["regret"], 1), ev.zahl(elf["regret"], 1)) == ("11,2", "2,3")
    assert (ev.prozent(eins["rate_lerner"]), ev.prozent(elf["rate_lerner"])) == ("24,9 %", "7,8 %")
    assert (ev.zahl(eins["faktor"], 1), ev.zahl(elf["faktor"], 1)) == ("2,6", "3,3")


def test_readme_nennt_die_gemessenen_zahlen():
    for s in ("5,6 %", "98,8 %", "17,8", "7,9", "12,4", "71,0 %", "28,6 %", "66,0", "38,2", "9,7 %", "24,9 %", "36,8 %", "72,0 %", "41,0 %", "6,8", "8,2", "10,0", "8,8",
              "0,448", "0,313", "0,109", "175,01", "0,208", "0,250", "0,540", "3,419", "50,8", "450,4", "17,1", "41,6", "40,9", "1,79", "5,16", "3,81", "1,6 %", "4,4 %", "3,3 %",
              "18,7", "77,7", "10,45", "320", "204", "11,2", "2,3", "7,8 %", "3,3"):
        assert s in README, s


# --- Wo der Lerner hängen bleibt ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tiefe, hoeher, auf_dem_weg", [(3, 32, 24), (5, 14, 13)])
def test_ohne_rutschen_bleiben_baum_lerner_mit_hoeherer_fehlerrate_meist_auf_dem_weg_des_experten(tiefe, hoeher, auf_dem_weg):
    lerner = next(i for i in C.VERGLEICHS_LERNER if ev.Settings(lerner=i).lerner_name == f"Baum, Tiefe {tiefe}")
    s = ev.Settings(lerner=lerner, laeufe=1)
    n_hoeher = auf_weg = 0
    for seed, inst in ev.feste_instanzen(10, 22, 0):
        politik = ev.lerne(inst.lab, ev.demonstrationen(inst, seed, 1), s.art, s.tiefe)
        v = ev.verschiebung(inst.lab, politik, inst.aktion, inst.experte, inst.T, u=0.0)
        if v.rate_lerner > v.rate_experte + 1e-12:
            n_hoeher += 1
            auf_weg += not ((v.besuche_lerner > 1e-12) & ~(v.besuche_experte > 1e-12)).any()
    assert (n_hoeher, auf_weg) == (hoeher, auf_dem_weg)


def test_standardfall_der_lerner_steht_79_schritte_auf_dem_zweiten_feld_des_expertenwegs():
    v = ev.analysiere(ev.Settings()).v
    besucht = v.besuche_lerner > 1e-12
    assert sorted(float(x) for x in v.besuche_lerner[besucht]) == pytest.approx([1.0, 79.0])
    assert (v.besuche_experte[besucht] > 0).all()


@pytest.mark.parametrize("rutschen, hoeher", [(0, [0, 0, 32, 14]), (5, None), (10, None), (20, None)])
def test_wie_oft_die_fehlerrate_unter_der_eigenen_verteilung_hoeher_ist(rutschen, hoeher):
    """Einleitung von README und App: mit 5, 10 und 20 % Rutschen in 39 oder 40 von 40 Labyrinthen höher, ohne Rutschen in 0, 0, 32 und 14 (Tabelle, 1-NN, Baum 3 und 5) und nie niedriger."""
    instanzen = ev.feste_instanzen(10, 22, rutschen)
    zahlen = []
    for lerner in C.VERGLEICHS_LERNER:
        zeilen = ev.raten_streuung(instanzen, lerner, 1)
        zahlen.append(sum(z["rate_lerner"] > z["rate_experte"] + 1e-12 for z in zeilen))
        if rutschen == 0:
            assert not any(z["rate_lerner"] < z["rate_experte"] - 1e-12 for z in zeilen), lerner
    if hoeher is None:
        assert all(n in (39, 40) for n in zahlen), zahlen
    else:
        assert zahlen == hoeher
