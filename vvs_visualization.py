"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import vvs_constants as C

_FELDER = [[0.0, C.COLOR_FREI], [0.34, C.COLOR_FREI], [0.34, C.COLOR_REGAL], [0.67, C.COLOR_REGAL], [0.67, "#cfcfcf"], [1.0, "#cfcfcf"]]


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _felder(lab) -> np.ndarray:
    """0 erreichbar, 1 Regal, 2 freie Zelle, die der Roboter nie erreichen kann."""
    z = np.where(lab.wand, 1.0, 2.0)
    for r, c in lab.zellen:
        z[r, c] = 0.0
    return z


def _wurzel(x):
    """Vorzeichenerhaltende Wurzel: Besuche von 1 und von 60 sollen beide sichtbar sein."""
    return np.sign(x) * np.sqrt(np.abs(x))


def _ticks(grenze, symmetrisch):
    kandidaten = [1, 5, 20, 60, 200, 400] if symmetrisch else [1, 2, 5, 10, 20, 40, 60, 100, 200, 400]
    pos = [k for k in kandidaten if k <= grenze]
    werte = ([-k for k in reversed(pos)] + [0] + pos) if symmetrisch else [0] + pos
    return [float(_wurzel(w)) for w in werte], [str(w) for w in werte]


def build_besuche(lab, werte, farbskala, titel_leiste, grenze, symmetrisch=False, hover_einheit="Besuche"):
    """Karte des Labyrinths, gefärbt nach `werte` (ein Wert je Zustand, z. B. erwartete Besuche) auf einer Wurzelskala; `grenze` ist der größte Betrag der Skala.
    Regale braun, nie erreichbare Felder grau, Start und Ziel umrandet."""
    zeilen, spalten = lab.zeilen, lab.spalten
    z = np.full((zeilen, spalten), np.nan)
    echt = np.full((zeilen, spalten), np.nan)
    for s, (r, c) in enumerate(lab.zellen):
        z[r, c] = _wurzel(werte[s])
        echt[r, c] = werte[s]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=_felder(lab), x=list(range(spalten)), y=list(range(zeilen)), zmin=-0.5, zmax=2.5, colorscale=_FELDER, showscale=False,
                             hoverinfo="skip", xgap=2, ygap=2))
    zeile_nr, spalte_nr = np.meshgrid(np.arange(1, zeilen + 1), np.arange(1, spalten + 1), indexing="ij")
    obergrenze = float(_wurzel(grenze))
    tickvals, ticktext = _ticks(grenze, symmetrisch)
    fig.add_trace(go.Heatmap(z=z, x=list(range(spalten)), y=list(range(zeilen)), colorscale=farbskala, hoverongaps=False, xgap=2, ygap=2,
                             zmin=-obergrenze if symmetrisch else 0.0, zmax=obergrenze, customdata=np.dstack([zeile_nr, spalte_nr, echt]),
                             hovertemplate="Zelle (%{customdata[0]}, %{customdata[1]}): %{customdata[2]:.2f} " + hover_einheit + "<extra></extra>",
                             colorbar=dict(title=dict(text=titel_leiste, side="right"), thickness=12, len=0.8, tickvals=tickvals, ticktext=ticktext)))
    xs = [c for _r, c in lab.zellen]
    ys = [r for r, _c in lab.zellen]
    for s, farbe, name in ((lab.start, "#2c5aa0", "Start"), (lab.ziel, "#2F6B65", "Ziel")):
        fig.add_trace(go.Scatter(x=[xs[s]], y=[ys[s]], mode="markers", marker=dict(symbol="square-open", size=26 if zeilen <= 10 else 22, color=farbe, line=dict(width=3)),
                                 name=name, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[-0.5, spalten - 0.5], y=[-0.5, zeilen - 0.5], mode="markers", marker=dict(opacity=0), showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=340, margin=dict(l=6, r=6, t=6, b=6), plot_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, constrain="domain", fixedrange=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, autorange="reversed", scaleanchor="x", fixedrange=True)
    return fig


FARBE_BESUCHE = [[0.0, "#fdf1d6"], [0.12, "#f3b562"], [0.5, "#d9622b"], [1.0, "#7a1f1f"]]
FARBE_DIFFERENZ = [[0.0, "#2c5aa0"], [0.5, "#f7f7f7"], [1.0, "#c0392b"]]


def build_raten(zeilen):
    """Fehlerrate unter der eigenen Verteilung gegen die unter der Verteilung des Experten, je festem Labyrinth (in Prozent); auf der Diagonalen gäbe es keine Verschiebung."""
    gruppen = {}
    for z in zeilen:
        gruppen.setdefault((round(100 * z["rate_experte"], 1), round(100 * z["rate_lerner"], 1)), []).append(z["seed"])
    xs, ys = [k[0] for k in gruppen], [k[1] for k in gruppen]
    anzahl = [len(v) for v in gruppen.values()]
    hoechst = max(10.0, max(ys + xs) * 1.08)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, hoechst], y=[0, hoechst], mode="lines", line=dict(color=C.COLOR_SCHRANKE, dash="dot"), name="gleiche Rate (keine Verschiebung)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", name="ein Labyrinth", text=[str(n) if n > 1 else "" for n in anzahl], textposition="top center",
                             marker=dict(color=C.COLOR_LERNER, size=[min(9 + 2 * n, 30) for n in anzahl], opacity=0.75),
                             customdata=[[n, ", ".join(str(s) for s in v[:6]) + (" …" if len(v) > 6 else "")] for n, v in zip(anzahl, gruppen.values())],
                             hovertemplate="%{customdata[0]} Labyrinth(e), Seeds %{customdata[1]}<br>Experte %{x:.1f} %, Lerner %{y:.1f} %<extra></extra>"))
    fig.update_xaxes(title_text="Fehlerrate unter der Verteilung des Experten (%) – Zahl neben dem Punkt: so viele Labyrinthe an derselben Stelle", range=[-1, hoechst])
    fig.update_yaxes(title_text="Fehlerrate unter der eigenen Verteilung (%)", range=[-1, hoechst])
    return _base(fig, 400)


def build_kette(v, eps):
    """Regret der Kette gegen ihre Länge, dazu die Worst-Case-Schranke T² · ε, die Gerade ε · t und die Marke ε · t = 1."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v["t"], y=v["schranke"], mode="lines", name="Schranke T² · ε (Worst Case)", line=dict(color=C.COLOR_SCHRANKE, dash="dash", width=2),
                             hovertemplate="T = %{x}: Schranke %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=v["t"], y=v["regret"], mode="lines", name="Regret der Kette (exakt)", line=dict(color=C.COLOR_LERNER, width=4),
                             hovertemplate="T = %{x}: Regret %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=v["t"], y=v["linear"], mode="lines", name="ε · T (linear)", line=dict(color=C.COLOR_LINE, width=2, dash="dot"),
                             hovertemplate="T = %{x}: ε · T = %{y:.2f}<extra></extra>"))
    T = int(v["t"][-1])
    if 1.0 / eps <= T:
        fig.add_vline(x=1.0 / eps, line_dash="dot", line_color="rgba(120,120,120,0.8)", annotation_text="ε · T = 1", annotation_position="top")
    fig.update_xaxes(title_text="Länge T der Kette")
    fig.update_yaxes(title_text="Regret", rangemode="tozero")
    return _base(fig, 400)


def build_gang(zeilen_sackgasse, zeilen_einbahn, hervorgehoben):
    """Regret geteilt durch ε · T gegen T für beide Gänge; der gewählte ist hervorgehoben."""
    fig = go.Figure()
    for zeilen, name, farbe, einbahn in ((zeilen_sackgasse, "Sackgasse", C.COLOR_RICHTIG, False), (zeilen_einbahn, "Einbahn", C.COLOR_LERNER, True)):
        aktiv = einbahn == hervorgehoben
        fig.add_trace(go.Scatter(x=[z["T"] for z in zeilen], y=[z["je_eps_T"] for z in zeilen], mode="lines+markers", name=name,
                                 line=dict(color=farbe, width=4 if aktiv else 2), opacity=1.0 if aktiv else 0.45, marker=dict(size=9 if aktiv else 6),
                                 hovertemplate="T = %{x}: Regret/(ε·T) = %{y:.2f}<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="Horizont T (= 6 · Länge des Hauptgangs)")
    fig.update_yaxes(title_text="Regret / (ε · T)", rangemode="tozero")
    return _base(fig, 380)
