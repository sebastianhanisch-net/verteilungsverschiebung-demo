"""Verteilungsverschiebung: Wo der Lerner hinkommt - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Der Lerner wird dort geprüft, wo er hinkommt, nicht dort, wo der Experte war. Die Demo zeigt die zwei Besuchsverteilungen im Labyrinth, die Fehlerrate unter beiden,
die Kette mit unumkehrbarem Fehler (exakt) und den Gang mit Stichgängen (Sackgasse gegen Einbahn): wann ein Fehler teuer ist und wann nicht.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import kette as K
import vvs_constants as C
import vvs_evaluation as ev
from vvs_layout import dunkles_design, kopf_css
from vvs_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from vvs_visualization import FARBE_BESUCHE, FARBE_DIFFERENZ, build_besuche, build_gang, build_kette, build_raten

st.set_page_config(page_title="Verteilungsverschiebung – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=16)
def _analyse(settings):
    return ev.analysiere(settings)


@st.cache_resource(show_spinner=False, max_entries=8)
def _vergleich(settings):
    return ev.vergleich(settings)


@st.cache_resource(show_spinner=False, max_entries=6)
def _instanzen(groesse, regal, rutschen):
    return ev.feste_instanzen(groesse, regal, rutschen)


@st.cache_data(show_spinner=False)
def _raten(groesse, regal, rutschen, lerner, laeufe):
    return ev.raten_streuung(_instanzen(groesse, regal, rutschen), lerner, laeufe)


@st.cache_data(show_spinner=False)
def _gang_reihe(einbahn, eps_prozent):
    return ev.gang_reihe(einbahn, eps_prozent)


@st.cache_data(show_spinner=False)
def _gang_lerner(lerner):
    return ev.gang_lerner(lerner)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in vvs_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔀 Verteilungsverschiebung: Wo der Lerner hinkommt")
st.markdown(
    """
Wer eine Regel aus **Vorführungen eines Experten** lernt, wird an den Feldern gemessen, die der **Lerner selbst besucht**, nicht an denen, auf denen der Experte war.
Macht der Lerner einen Fehler, kann er an Orte geraten, die der Experte nie zeigte, oder auf dem Weg des Experten hängen bleiben: seine **Fehlerrate je Schritt** ist unter seiner eigenen Verteilung oft höher als unter der des Experten: in 40 festen Labyrinthen (10 × 10, ein Lauf) bei 5, 10 und 20 % Rutschen in 39 oder 40, ohne Rutschen je nach Lerner in 0 bis 32 (dort nie niedriger). Diese Demo
misst, **um wie viel**, und zeigt, **wann das teuer wird und wann nicht**: Es hängt davon ab, ob ein Fehler wieder gutzumachen ist. Dies ist das zweite Stück einer Reihe
zum **Lernen aus Demonstrationen** (Imitation Learning); das erste ist „Verhaltensklonen: Nachahmen aus Beispielen“.

Weiter unten: das **🔬 Experiment** über 40 feste Labyrinthe, die **⛓️ Kette**, der **🚪 Gang mit Stichgängen**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/verteilungsverschiebung-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter lernt aus den Wegen eines **Experten** eine Regel „Feld → Richtung“. Entscheidend ist, **wo** man die Regel prüft: nicht auf den Feldern, auf denen der Experte war, sondern auf denen, die der Roboter **selbst besucht**. Macht er einen Fehler, kann er auf Felder geraten, die der Experte nie gezeigt hat, oder auf dem Weg des Experten hängen bleiben. Seine Fehlerrate je Schritt ist auf den eigenen Feldern oft höher als auf denen des Experten: mit Rutschen in fast allen gemessenen Labyrinthen, ohne Rutschen nicht in allen.

Zwei Karten zeigen, wo sich Experte und Roboter aufhalten. Die **Kette** und der **Gang** sind kleine Welten, in denen sich exakt rechnen lässt, was ein Fehler kostet. Das hängt davon ab, ob man ihn wieder gutmachen kann (Sackgasse) oder nicht (Einbahn).

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/verteilungsverschiebung-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Demo", expanded=True):
    st.markdown(
        """
1. **Der Experte** läuft im Labyrinth den kürzesten Weg; ein **Lerner** (Tabelle, 1-NN oder flacher Baum) macht aus seinen Vorführungen eine Regel.
2. **Zwei Karten** zeigen, wie oft der Experte und wie oft der Lerner (erwartet, aus fortgeschriebenen Zustandsverteilungen) auf jedem Feld ist. Die **Fehlerrate** ist der
   Anteil der Schritte vor dem Ziel, in denen die Regel eine andere Richtung wählt als der Experte, einmal gewichtet mit den Besuchen des Experten, einmal mit den eigenen.
3. Die **Kette** und der **Gang** sind kleine Welten, in denen man die Kosten eines Fehlers exakt rechnen kann: In der Kette ist der Fehler unumkehrbar, im Gang mit
   Stichgängen hängt es davon ab, ob man aus dem Stichgang zurückkommt.

*Abgrenzung:* In Statistik und maschinellem Lernen heißt es Kovariatenverschiebung, wenn Trainings- und Testdaten verschieden verteilt sind. Hier ist die Verschiebung **selbst
erzeugt**: Der Lerner bestimmt mit seinen Entscheidungen, wohin er kommt.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🗺️ Labyrinth")
    groesse = st.slider("Kantenlänge des Rasters", *bounds("groesse_slider"), key="groesse_slider", help="Das Labyrinth ist quadratisch; der Start liegt unten links, die Packstation oben rechts.")
    regal = st.slider("Regale in % der Felder", *bounds("regal_slider"), key="regal_slider", help="Wahrscheinlichkeit, mit der ein Feld ein Regal ist (der tatsächliche Anteil schwankt je Labyrinth). Ein Labyrinth wird so lange neu gezogen, bis die Packstation erreichbar ist.")
    rutschen = st.slider("Rutschen in % der Schritte", *bounds("rutschen_slider"), key="rutschen_slider", help="Mit dieser Wahrscheinlichkeit läuft der Roboter statt in die gewählte Richtung in eine der beiden Querrichtungen (je die Hälfte).")
    seed = st.number_input("Zufalls-Seed des Labyrinths", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("🎓 Lerner")
    lerner = st.selectbox("Lerner", options=list(range(C.LERNER_MIN, C.LERNER_MAX + 1)), format_func=lambda i: C.LERNER_NAMEN[i], key="lerner_select",
                          help="Tabelle: merkt sich die gezeigte Richtung je Feld. 1-NN: Richtung des nächsten bekannten Felds. Baum: Entscheidungsbaum der gewählten Tiefe auf Zeile und Spalte.")
    laeufe = st.slider("Läufe des Experten (Daten)", *bounds("laeufe_slider"), key="laeufe_slider", help="Aus wie vielen Läufen des Experten der Lerner lernt. Ohne Rutschen ist jeder Lauf derselbe Weg.")
    st.header("⛓️ Kette und Gang")
    eps_prozent = st.slider("Fehlerrate ε in % je Schritt", *bounds("eps_slider"), key="eps_slider", step=0.1, format="%.1f",
                            help="Mit dieser Wahrscheinlichkeit wählt der Lerner in jedem Schritt eine falsche Richtung: in der Kette unumkehrbar, im Gang in einer der drei anderen Richtungen.")
    laenge_kette = st.slider("Länge T der Kette", *bounds("kette_slider"), key="kette_slider", help="Zahl der Schritte der Kette.")
    gang = st.selectbox("Gang mit Stichgängen", options=[C.GANG_SACKGASSE, C.GANG_EINBAHN], format_func=lambda i: C.GANG_NAMEN[i], key="gang_select",
                        help="Sackgasse: aus einem Stichgang kommt man zurück. Einbahn: kein Zurück, bis zum Horizont kostet jeder Schritt −1.")

sync_query_params({"groesse_slider": int(groesse), "regal_slider": int(regal), "seed_input": int(seed), "rutschen_slider": int(rutschen),
                   "laeufe_slider": int(laeufe), "lerner_select": int(lerner), "eps_slider": float(eps_prozent), "kette_slider": int(laenge_kette), "gang_select": int(gang)})

settings = ev.Settings(int(groesse), int(regal), int(seed), int(rutschen), int(laeufe), int(lerner))
a = _analyse(settings)
lab, v = a.inst.lab, a.v

# --- 1. Zwei Besuchsverteilungen ------------------------------------------------------------------------------------------------------------

st.markdown(f"## 1️⃣ Wo der Experte war und wo der Lerner hinkommt: {settings.lerner_name}")
zmax = float(max(v.besuche_experte.max(), v.besuche_lerner.max(), 1e-9))
k1, k2, k3 = st.columns(3)
with k1:
    st.markdown("**Experte**")
    st.plotly_chart(build_besuche(lab, v.besuche_experte, FARBE_BESUCHE, "Besuche", zmax), width="stretch", key="karte_experte")
with k2:
    st.markdown("**Lerner**")
    st.plotly_chart(build_besuche(lab, v.besuche_lerner, FARBE_BESUCHE, "Besuche", zmax), width="stretch", key="karte_lerner")
with k3:
    st.markdown("**Unterschied (Lerner minus Experte)**")
    grenze = float(max(np.abs(v.besuche_lerner - v.besuche_experte).max(), 1e-9))
    st.plotly_chart(build_besuche(lab, v.besuche_lerner - v.besuche_experte, FARBE_DIFFERENZ, "Differenz", grenze, symmetrisch=True, hover_einheit="Besuche mehr"), width="stretch", key="karte_diff")
st.caption(
    f"Die Farbe zeigt die **erwartete Zahl der Besuche** je Feld in {a.inst.T} Schritten, ohne die Packstation (der Experte erreicht sie nach {ev.zahl(v.schritte_experte, 1)} Schritten im Mittel, danach ist er dort). "
    "Die Farbskala ist eine Wurzelskala, damit Felder mit einem Besuch und mit sechzig Besuchen beide sichtbar bleiben. Braun: Regale; grau: Felder, die nie erreichbar sind. Rot im Unterschied: Felder, auf denen sich der Lerner öfter aufhält als der Experte; blau: seltener."
)

m1, m2, m3 = st.columns(3)
m1.metric("Fehlerrate unter der Verteilung des Experten", ev.prozent(v.rate_experte), delta="auf dem Weg des Experten", delta_color="off")
m2.metric("Fehlerrate unter der eigenen Verteilung", ev.prozent(v.rate_lerner), delta="dort, wo der Lerner ist", delta_color="off")
m3.metric("Schritte vor dem Ziel", f"{ev.zahl(v.schritte_experte, 1)} → {ev.zahl(v.schritte_lerner, 1)}", delta=f"Experte → Lerner; Regret {ev.zahl(v.bew.regret)}", delta_color="off")

kind, text = ev.verdict_verschiebung(settings.lerner_name, v, settings.rutschen)
getattr(st, kind)(text)

st.markdown("#### Die vier Vergleichs-Lerner im selben Labyrinth")
zeilen_v = _vergleich(settings)
tabelle = [{"Lerner": z["name"], "Fehlerrate Experte": ev.prozent(z["v"].rate_experte), "Fehlerrate eigene": ev.prozent(z["v"].rate_lerner),
            "Faktor": "–" if z["v"].faktor is None else ev.zahl(z["v"].faktor, 1), "Regret": ev.zahl(z["v"].bew.regret), "ε (eigene Verteilung)": ev.zahl(z["v"].eps_eigen, 3),
            "Schranke u · T · ε": ev.zahl(z["v"].schranke, 1), "Schranke hält": "ja" if z["v"].schranke_haelt else "nein"} for z in zeilen_v]
st.dataframe(tabelle, hide_index=True, width="stretch")
st.caption(
    f"Gleiche Demonstrationen für alle vier Lerner ({settings.laeufe} {'Lauf' if settings.laeufe == 1 else 'Läufe'} des Experten). **Schranke u · T · ε:** Regret ≤ u · T · ε mit ε unter der "
    f"**eigenen** Verteilung des Lerners und u = {ev.zahl(v.u, 1)} hier (Ross et al. 2011, Theorem 2.2); sie sagt den Regret nicht voraus, sie begrenzt ihn nur und ist meist locker. Theorem 2.2 ist bei Ross et al. für Kosten in [0, 1] formuliert; hier ist u der Verlust an Rest-Ertrag, und ihr Beweis (eine Teleskopsumme über die Zeitschritte) benutzt die Beschränkung nicht. "
    "Die Worst-Case-Schranke T² · ε unter der Verteilung des Experten (Theorem 2.1) setzt Kosten in [0, 1] je Schritt voraus; die Belohnung im Labyrinth (−1 und +9) erfüllt das nicht, "
    "deshalb steht sie hier nicht (die Kette weiter unten erfüllt es)."
)

st.markdown("---")

# --- Experiment ------------------------------------------------------------------------------------------------------------------------------

inst40 = _instanzen(settings.groesse, settings.regal, settings.rutschen)
st.subheader("🔬 Experiment: Wie groß ist die Verschiebung im Mittel?")
st.caption(
    f"{len(inst40)} feste Labyrinthe (Zufalls-Seeds {C.SWEEP_SEEDS[0]} bis {C.SWEEP_SEEDS[-1]}) mit der Kantenlänge, dem Regalanteil und dem Rutschen aus der Seitenleiste; in jedem lernt der "
    f"gewählte Lerner aus {settings.laeufe} {'Lauf' if settings.laeufe == 1 else 'Läufen'} des Experten. Je Labyrinth ein Punkt: links-unten bedeutet kleine Fehlerrate, über der Diagonalen "
    "ist der Lerner unter seiner eigenen Verteilung schlechter als unter der des Experten."
)
zeilen40 = _raten(settings.groesse, settings.regal, settings.rutschen, settings.lerner, settings.laeufe)
st.plotly_chart(build_raten(zeilen40), width="stretch", key="raten_chart")
kind, text = ev.verdict_raten(zeilen40, settings.lerner_name, settings.laeufe, settings.rutschen)
getattr(st, kind)(text)

st.markdown("---")

# --- Kette -----------------------------------------------------------------------------------------------------------------------------------

st.markdown("## ⛓️ Die Kette: ein Fehler, der sich nicht wieder gutmachen lässt")
st.markdown(
    "Zwei Zustände: **auf Kurs** (Kosten 0) und **Falle** (Kosten 1 je Schritt, absorbierend). In jedem Schritt auf Kurs wählt der Lerner mit der Wahrscheinlichkeit ε die falsche "
    "Aktion und landet in der Falle; der Experte bleibt auf Kurs. Dann ist der Regret exakt $T - \\frac{1 - (1-\\varepsilon)^T}{\\varepsilon}$."
)
zk = ev.kette_zeile(int(laenge_kette), float(eps_prozent))
verlauf = K.verlauf(int(laenge_kette), zk["eps"])
c1, c2, c3 = st.columns(3)
c1.metric("Regret der Kette", ev.zahl(zk["regret"]), delta=f"ε · T = {ev.zahl(zk['eps_T'], 1)}", delta_color="off")
c2.metric("Schranke T² · ε", ev.zahl(zk["schranke"]), delta="Worst Case, nicht Vorhersage", delta_color="off")
c3.metric("Regret / (ε · T²)", ev.zahl(zk["regret_je_eps_T2"], 3), delta="höchstens 1/2", delta_color="off")
st.plotly_chart(build_kette(verlauf, zk["eps"]), width="stretch", key="kette_chart")
kind, text = ev.verdict_kette(zk)
getattr(st, kind)(text)

st.markdown("---")

# --- Gang ------------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🚪 Der Gang mit Stichgängen: derselbe Fehler, andere Kosten")
st.markdown(
    f"Ein Hauptgang (Start links, Ziel rechts) mit Stichgängen der Tiefe 6 alle 4 Felder, Rutschen {ev.prozent(C.GANG_P)}. Der Experte bleibt im Hauptgang. Der Lerner ist hier der Experte mit "
    f"einer Fehlerrate ε = {ev.zahl(eps_prozent, 1)} % in jedem Feld. In der **Sackgasse** kommt man aus einem Stichgang zurück, in der **Einbahn** nicht."
)
reihe_s = _gang_reihe(False, float(eps_prozent))
reihe_e = _gang_reihe(True, float(eps_prozent))
st.plotly_chart(build_gang(reihe_s, reihe_e, bool(gang)), width="stretch", key="gang_chart")
reihe = reihe_e if gang == C.GANG_EINBAHN else reihe_s
st.dataframe([{"Länge": z["laenge"], "T": z["T"], "Regret": ev.zahl(z["regret"], 3), "Regret / (ε · T)": ev.zahl(z["je_eps_T"], 3), "Regret / (ε · T²)": ev.zahl(z["je_eps_T2"], 4),
               "u": ev.zahl(z["u"], 1), "u / T": ev.zahl(z["u_je_T"], 2)} for z in reihe], hide_index=True, width="stretch")
kind, text = ev.verdict_gang(gang == C.GANG_EINBAHN, reihe, float(eps_prozent))
getattr(st, kind)(text)
st.caption(
    "*u* ist der größte Verlust an Rest-Ertrag durch eine einzige Abweichung vom Experten (Ross et al. 2011, Abschnitt 2.2), gerechnet über den Horizont. In der Sackgasse ändert sich *u* "
    "mit der Länge des Gangs nicht (*u* / *T* sinkt), in der Einbahn wächst *u* ungefähr mit *T* (*u* / *T* bleibt nahe bei 1)."
)

st.markdown("#### Große Verschiebung, mäßige Kosten: gelernte Lerner in der Sackgasse")
st.markdown(
    f"Im Gang der Länge {C.GANG_LERNER_LAENGE} (T = {6 * C.GANG_LERNER_LAENGE}) lernen drei Lerner aus {C.GANG_LERNER_LAEUFE} Läufen des Experten (Mittel über {len(C.SWEEP_SEEDS)} feste Zufalls-Seeds). "
    "Ihre Fehlerrate ist unter der eigenen Verteilung ein Vielfaches der unter der des Experten, aber der Regret bleibt mäßig (gegen einen Ertrag des Experten von −10,1): Der Lerner verbringt nur einen kleinen Teil der Zeit im Stichgang (er gerät nur durch Rutschen hinein)."
)
gl = [_gang_lerner(i) for i in C.GANG_LERNER]
st.dataframe([{"Lerner": z["name"], "Fehlerrate Experte": ev.prozent(z["rate_experte"]), "Fehlerrate eigene": ev.prozent(z["rate_lerner"]), "Faktor": "–" if z["faktor"] is None else ev.zahl(z["faktor"], 1),
               "Regret (Mittel)": ev.zahl(z["regret"]), "Regret (größter)": ev.zahl(z["regret_max"]), "Zeit im Stichgang": ev.prozent(z["zeit_stichgang"])} for z in gl],
             hide_index=True, width="stretch")
kind, text = ev.verdict_gang_lerner(gl)
getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Eine große Verschiebung kostet viel** | Nicht immer: In der Sackgasse ist die Fehlerrate des Lerners ein Vielfaches der des Experten, der Regret aber mäßig, weil der Lerner nur selten in einen Stichgang gerät. Ob er zurückfindet, hängt von der gelernten Regel ab (der Experte mit Fehlern kommt zurück). | – |
| **Der Regret wächst quadratisch in T** | In dieser Demo nur in der Kette ungefähr quadratisch, und nur solange ε · T deutlich unter 1 liegt; danach wächst er nur noch ungefähr linear (≈ *T* − 1/ε). Die Schranke T² · ε ist ein Worst-Case-Satz, keine Vorhersage. | – |
| **Mehr Vorführungen des Experten beseitigen die Verschiebung** | Ohne Rutschen zeigt jeder weitere Lauf denselben Weg, die Daten ändern sich nicht. Mit Rutschen senken mehr Läufe Fehlerrate und Regret deutlich (Tabelle, 10 % Rutschen: Regret 11,2 → 2,3 bei 11 Läufen), der Faktor „eigene gegen Experten“ bleibt aber bestehen (2,6 → 3,3): Felder abseits des Wegs besucht der Experte selten. | Nachfolger: DAgger (der Experte beschriftet die Felder, die der Lerner besucht) |
| **Kosten in [0, 1] je Schritt** | Voraussetzung der Schranke T² · ε; das Labyrinth erfüllt sie nicht, die Kette schon. Für das Labyrinth zeigt die Demo die Schranke *u* · *T* · ε. | – |
| **Ein Labyrinthtyp, ein Experte, drei Lerner** | Die Zahlen gelten für Raster dieser Art und die genannten Zufalls-Seeds; sie zeigen eine Größenordnung, keine feste Rate. | – |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/verteilungsverschiebung-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein Modell mit Übergängen $P(t \mid s, a)$ und Belohnung $r(s, a)$, ein Experte $\pi^*$ und eine gelernte Regel $\hat\pi$. Gesucht ist, wie stark sich die Besuche des Lerners von denen des Experten unterscheiden und was das an Rückgabe kostet.

| Symbol | Bedeutung |
|---|---|
| $d_t^{\pi}$ | Verteilung über die Felder nach $t$ Schritten unter der Regel $\pi$ |
| $w^{\pi}(s)$ | erwartete Zahl der Besuche von $s$ in $T$ Schritten, ohne die Packstation |
| $e(s)$ | Fehler auf $s$: Wahrscheinlichkeit, dass die Regel dort eine andere Richtung wählt als der Experte |
| $\varepsilon_{\text{Experte}}$, $\varepsilon_{\text{Lerner}}$ | Fehlerrate je Schritt vor dem Ziel, gewichtet mit den Besuchen des Experten bzw. des Lerners |
| $u$ | größter Verlust an Rest-Ertrag durch eine einzige Abweichung vom Experten |
| $\text{Regret}$ | Rückgabe des Experten minus Rückgabe des Lerners in $T$ Schritten |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/verteilungsverschiebung-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind ein Modell (Übergänge $P(t \mid s, a)$, Belohnung $r(s, a)$), ein Experte $\pi^*$ und eine gelernte Regel $\hat\pi$. Gesucht ist, wie stark sich die Zustandsverteilung
des Lerners von der des Experten unterscheidet und was das an Rückgabe kostet.

| Symbol | Bedeutung |
|---|---|
| $d_t^{\pi}$ | Verteilung über die Zustände nach $t$ Schritten unter der Regel $\pi$ ($d_0$ = Start, $d_{t+1} = d_t P_\pi$) |
| $w^{\pi}(s)$ | erwartete Zahl der Besuche von $s$ in $T$ Schritten, $w^{\pi}(s) = \sum_{t<T} d_t^{\pi}(s)$, ohne die Packstation |
| $e(s)$ | Fehler auf $s$: $e(s) = 1 - \hat\pi(\pi^*(s) \mid s)$ |
| $\varepsilon_{\text{Experte}}$, $\varepsilon_{\text{Lerner}}$ | Fehlerrate je Schritt vor dem Ziel, $\sum_s w^{\pi}(s)\, e(s) \,/\, \sum_s w^{\pi}(s)$ mit $\pi = \pi^*$ bzw. $\pi = \hat\pi$ |
| $\varepsilon$ (Ross) | mittlerer Fehler je Zeitschritt unter der Verteilung des Lerners, $\frac{1}{T}\sum_{t<T} d_t^{\hat\pi} \cdot e$ |
| $u$ | größter Verlust an Rest-Ertrag durch eine einzige Abweichung vom Experten über alle Zustände, Aktionen und Restlängen |
| $J_T(\pi)$, Regret | Rückgabe in $T$ Schritten; $\text{Regret} = J_T(\pi^*) - J_T(\hat\pi)$ |

**Die Kette.** Zwei Zustände, Kosten $0$ auf Kurs und $1$ in der Falle (absorbierend), Fehlerwahrscheinlichkeit $\varepsilon$ je Schritt auf Kurs. Die Wahrscheinlichkeit, zum Zeitpunkt $t$ in der Falle zu sein,
ist $1 - (1-\varepsilon)^t$; der Regret ist ihre Summe über $t = 0, \dots, T-1$:
$\text{Regret} = T - \frac{1 - (1-\varepsilon)^T}{\varepsilon}$. Wegen $1 - (1-\varepsilon)^t \le t\varepsilon$ gilt $\text{Regret} \le \varepsilon T(T-1)/2 \le T^2 \varepsilon$.
Für $\varepsilon T \ll 1$ ist der Regret etwa $\varepsilon T^2/2$, für $\varepsilon T \gg 1$ etwa $T - 1/\varepsilon$.

**Handbeispiel.** $T = 3$, $\varepsilon = 0{,}1$: In der Falle ist man zu den Zeitpunkten $0, 1, 2$ mit den Wahrscheinlichkeiten $0$, $0{,}1$, $1 - 0{,}9^2 = 0{,}19$. Regret $= 0 + 0{,}1 + 0{,}19 = 0{,}29$;
geschlossen: $3 - (1 - 0{,}9^3)/0{,}1 = 3 - 2{,}71 = 0{,}29$. Die Schranke $T^2 \varepsilon = 0{,}9$ hält und ist um den Faktor $3{,}1$ zu groß.

**Literatur.** S. Ross, G. J. Gordon, J. A. Bagnell: *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*, AISTATS 2011, PMLR 15, S. 627–635:
Abschnitt 2.1, Theorem 2.1 ($C(\pi) \le C(\pi^*) + T^2\varepsilon$ für Kosten in $[0,1]$ und $\varepsilon$ unter der Verteilung des Experten) und Abschnitt 2.2, Theorem 2.2
($C(\pi) \le C(\pi^*) + u T \varepsilon$ mit $\varepsilon$ unter der eigenen Verteilung). $C$ sind hier die erwarteten Gesamtkosten in $T$ Schritten (bei Ross et al. $J$ genannt; $J_T$ oben ist die Rückgabe).
Ross et al. nennen die Schranke $T^2\varepsilon$ scharf und verweisen auf Beispiele von Kääriäinen (2006) und von Ross und Bagnell (2010); die Demo rechnet diese nicht nach.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
