"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Verdikte je Preset."""

import kette as K
import vvs_constants as C
import vvs_evaluation as ev
import vvs_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            assert spec.lo <= preset[key] <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    p = C.PRESETS[first]
    assert ev.Settings(p["groesse"], p["regal"], p["seed"], p["rutschen"], p["laeufe"], p["lerner"]) == ev.Settings()
    assert (p["eps"], p["kette"], p["gang"]) == (C.DEFAULT_EPS, C.DEFAULT_KETTE, C.DEFAULT_GANG)


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_lerner_index_und_namen_passen_zusammen():
    assert len(C.LERNER_NAMEN) == C.LERNER_MAX - C.LERNER_MIN + 1
    assert [ev.Settings(lerner=i).art for i in range(10)] == ["Tabelle", "1-NN"] + ["Baum"] * 8
    assert C.LERNER_NAMEN[4] == "Baum, Tiefe 3" and C.LERNER_NAMEN[6] == "Baum, Tiefe 5"
    assert [C.LERNER_NAMEN[i] for i in C.VERGLEICHS_LERNER] == ["Tabelle", "1-NN", "Baum, Tiefe 3", "Baum, Tiefe 5"]
    assert [C.LERNER_NAMEN[i] for i in C.GANG_LERNER] == ["Tabelle", "1-NN", "Baum, Tiefe 5"]


def test_jedes_preset_zeigt_den_beschriebenen_fall():
    p = C.PRESETS
    assert p["Mit Rutschen (10 %): Tabelle"]["rutschen"] == 10 and p["Mit Rutschen (10 %): Tabelle"]["lerner"] == 0
    lang = p["Lange Kette (ε · T = 8)"]
    assert round(lang["eps"] / 100 * lang["kette"], 9) == 8.0
    assert p["Einbahn statt Sackgasse"]["gang"] == C.GANG_EINBAHN and p["Standardfall: flacher Baum"]["gang"] == C.GANG_SACKGASSE


def test_jedes_preset_liefert_alle_verdikte_ohne_fehler_und_ohne_nan():
    for name, preset in C.PRESETS.items():
        s = ev.Settings(preset["groesse"], preset["regal"], preset["seed"], preset["rutschen"], preset["laeufe"], preset["lerner"])
        a = ev.analysiere(s)
        verdikte = [ev.verdict_verschiebung(s.lerner_name, a.v, s.rutschen), ev.verdict_kette(ev.kette_zeile(preset["kette"], preset["eps"])),
                    ev.verdict_gang(preset["gang"] == C.GANG_EINBAHN, ev.gang_reihe(preset["gang"] == C.GANG_EINBAHN, preset["eps"]), preset["eps"])]
        for kind, text in verdikte:
            assert kind in {"success", "info", "warning"} and "nan" not in text and "None" not in text, name
