"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange) und haben feste Bereiche, damit nichts springt und Touch-Geräte nicht hängen."""

import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import sav_constants as C
from sav_evaluation import ganz, wert

ABSTAND_UNTEN, ABSTAND_OBEN = 1e-4, 1e3          # Grenzen der logarithmischen Achse für J/J* - 1
WEG_HOEHE = 4e3                                  # Zeile „weggelaufen“ oberhalb der Achse


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def abstand(x) -> float:
    """J/J* - 1, auf die Achsengrenzen begrenzt; unendlich bleibt unendlich."""
    x = wert(x)
    if not math.isfinite(x):
        return float("inf")
    return min(max(x - 1.0, ABSTAND_UNTEN), ABSTAND_OBEN)


def figur_fahrt(fahrten: dict, namen: dict, farben: dict, hoehe: float):
    """Ort des (ersten) Wagens über den Schritten, ohne Politik-Rauschen; alle Regeln bekommen dieselben Störungen."""
    fig = go.Figure()
    for key, xs in fahrten.items():
        ort = [float(np.clip(v, -10 * hoehe, 10 * hoehe)) if np.isfinite(v) else None for v in xs[:, 0]]
        fig.add_trace(go.Scatter(x=list(range(len(ort))), y=ort, mode="lines", name=namen[key],
                                 line=dict(color=farben[key], width=4 if key == "optimum" else 2, dash="dot" if key == "optimum" else "solid"),
                                 hovertemplate="Schritt %{x}: Ort %{y:.2f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=C.FARBE_GRAU, width=1))
    fig.update_xaxes(title_text="Schritt", range=[0, C.LIVE_SCHRITTE])
    fig.update_yaxes(title_text="Ort des Wagens (Ziel: 0)", range=[-hoehe, hoehe])
    return _base(fig, height=380)


def figur_punkte(werte: dict, namen: dict, farben: dict):
    """Ein Punkt je Lauf: J/J* - 1 (logarithmisch), weggelaufene Läufe in einer eigenen Zeile oben; Strich: q90."""
    fig = go.Figure()
    for i, (key, liste) in enumerate(werte.items()):
        y = [abstand(x) for x in liste]
        hat = [v if math.isfinite(v) else WEG_HOEHE for v in y]
        versatz = (np.arange(len(liste)) % 8 - 3.5) / 22.0
        fig.add_trace(go.Scatter(x=(i + versatz).tolist(), y=hat, mode="markers", name=namen[key], marker=dict(color=farben[key], size=7, opacity=0.75),
                                 hovertemplate="J/J* − 1 = %{y:.4f}<extra></extra>"))
        rang = sorted(wert(x) for x in liste)
        q90 = rang[math.ceil(0.9 * len(rang)) - 1]
        hoehe = abstand(q90) if math.isfinite(q90) else WEG_HOEHE
        fig.add_trace(go.Scatter(x=[i - 0.3, i + 0.3], y=[hoehe, hoehe], mode="lines", line=dict(color=farben[key], width=3), showlegend=False,
                                 hovertemplate="q90<extra></extra>"))
    fig.add_hline(y=C.SCHWELLE - 1.0, line=dict(color=C.FARBE_OPT, width=1, dash="dash"), annotation_text="1,10", annotation_position="top left")
    fig.add_hline(y=2e3, line=dict(color=C.FARBE_GRAU, width=1, dash="dot"))
    fig.update_xaxes(tickvals=list(range(len(werte))), ticktext=[namen[k] for k in werte], range=[-0.6, len(werte) - 0.4])
    fig.update_yaxes(title_text="J/J* − 1 (oben: weggelaufen)", type="log", range=[math.log10(ABSTAND_UNTEN * 0.7), math.log10(WEG_HOEHE * 2)],
                     tickvals=[1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, WEG_HOEHE], ticktext=["0,0001", "0,001", "0,01", "0,1", "1", "10", "100", "1 000", "weg"])
    fig.update_layout(showlegend=False)
    return _base(fig, height=420)


def figur_kurven(zeilen_je_verfahren: dict, namen: dict, farben: dict, feld: str):
    """Oben J/J* - 1 (q90 oder Median) über den Schritten, unten der Anteil weggelaufener Läufe; Zufalls-Seed 1000."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.08)
    for key, zeilen in zeilen_je_verfahren.items():
        budgets = sorted(int(b) for b in zeilen)
        kz = [zeilen[str(b)]["mess"][0] for b in budgets]
        y = [abstand(z[feld]) if z[feld] is not None else WEG_HOEHE for z in kz]
        fig.add_trace(go.Scatter(x=budgets, y=y, mode="lines+markers", name=namen[key], line=dict(color=farben[key], width=2.5),
                                 hovertemplate="%{x} Schritte: %{y:.4f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=budgets, y=[100 * z["instabil"] for z in kz], mode="lines+markers", name=namen[key], showlegend=False,
                                 line=dict(color=farben[key], width=1.5), hovertemplate="%{x}: %{y:.0f} %<extra></extra>"), row=2, col=1)
    fig.add_hline(y=C.SCHWELLE - 1.0, line=dict(color=C.FARBE_OPT, width=1, dash="dash"), annotation_text="1,10", annotation_position="top right", row=1, col=1)
    budgets = list(C.BUDGETS)
    ticks = [b for b in budgets if b in (8, 32, 128, 512, 2000, 8000, 32000)]
    for zeile in (1, 2):
        fig.update_xaxes(type="log", tickvals=ticks, ticktext=[ganz(b) for b in ticks],
                         range=[math.log10(budgets[0] * 0.8), math.log10(budgets[-1] * 1.25)], row=zeile, col=1)
    fig.update_xaxes(title_text="Schritte in der Umgebung je Lauf", row=2, col=1)
    fig.update_yaxes(title_text="J/J* − 1 (oben: weg)", type="log", range=[math.log10(ABSTAND_UNTEN * 0.7), math.log10(WEG_HOEHE * 2)],
                     tickvals=[1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, WEG_HOEHE], ticktext=["0,0001", "0,001", "0,01", "0,1", "1", "10", "100", "1 000", "weg"],
                     row=1, col=1)
    fig.update_yaxes(title_text="weg %", range=[0, 105], row=2, col=1)
    return _base(fig, height=520)
