"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: lädt app.py mit den Standardeinstellungen, klickt jeden Preset-Button, fährt jeden Regler an seine
Grenzen und prüft, dass kein Python-Fehler auftritt (insbesondere `StreamlitDuplicateElementId` bei mehreren `st.plotly_chart` ohne eindeutiges key= und
`StreamlitAPIException` bei Reglern mit berechneten Grenzen)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_jeder_lerner_und_jeder_gang_der_auswahl_laeuft_durch():
    for wert in range(10):
        at = _fresh_app()
        at.sidebar.selectbox(key="lerner_select").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (wert, [str(e) for e in at.exception])
    for wert in (0, 1):
        at = _fresh_app()
        at.sidebar.selectbox(key="gang_select").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (wert, [str(e) for e in at.exception])


def test_alle_regler_zugleich_am_minimum_und_am_maximum():
    """Eckfall-Matrix (DEMO-PLAYBOOK §1d): die Kombination aller Minima und aller Maxima der Seitenleiste."""
    for kante in ("min", "max"):
        at = _fresh_app()
        for s in at.sidebar.slider:
            s.set_value(s.min if kante == "min" else s.max)
        at.sidebar.selectbox(key="lerner_select").set_value(0 if kante == "min" else 9)
        at.sidebar.selectbox(key="gang_select").set_value(0 if kante == "min" else 1)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (kante, [str(e) for e in at.exception])


def test_die_seite_zeigt_karten_kette_gang_und_verdikte():
    at = _fresh_app()
    ueberschriften = [m.value for m in at.markdown]
    assert any("Wo der Experte war und wo der Lerner hinkommt" in u for u in ueberschriften)
    assert any("Die Kette" in u for u in ueberschriften) and any("Der Gang mit Stichgängen" in u for u in ueberschriften)
    assert [s.value for s in at.subheader if s.value.startswith("🔬")] == ["🔬 Experiment: Wie groß ist die Verschiebung im Mittel?"]
    assert len(at.metric) == 6 and len(at.warning) + len(at.info) + len(at.success) >= 5
