"""Welches Verfahren wann? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Vergleich von vier Lernverfahren für stetige Aktionen in sieben Lagen. Die Messungen sind vorgerechnet (`sav_daten.json`, Erzeuger
`tools/sav_erzeugen.py`); live läuft nur ein Lauf je Verfahren zum Anschauen.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)

import sav_beispiel as B
import sav_constants as C
import sav_daten as D
import sav_evaluation as ev
import sav_lagen as L
import sav_welt as w
from sav_layout import dunkles_design, kopf_css
from sav_pdf_export import bericht
from sav_presets import (bounds, init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets,
                         sync_query_params, SETTING_SPECS)
from sav_visualization import figur_fahrt, figur_kurven, figur_punkte

modul_frisch.aktualisieren(__file__)

st.set_page_config(page_title="Welches Verfahren wann? – Sebastian Hanisch", layout="wide")


def name(lage: str, verfahren: str) -> str:
    if lage == "grenze" and verfahren == "kritiker":
        return "Kritiker (Ziel ungekappt)"
    return C.VERFAHREN_NAMEN[verfahren]


def namen_fuer(lage: str) -> dict:
    return {v: name(lage, v) for v in L.verfahren_liste(lage)}


@st.cache_data(show_spinner="Ein Lauf je Verfahren wird gerechnet …", max_entries=64)
def _beispiel(lage: str, budget: int, seed: int):
    return [B.lauf(lage, v, budget, seed) for v in L.verfahren_liste(lage)]


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in sav_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧭 Welches Verfahren wann?")
st.markdown(
    """
Eine **stetige Aktion** ist eine Zahl, zum Beispiel wie stark ein Wagen beschleunigt. Vier Verfahren lernen dafür eine Regel: **Modell schätzen,
dann rechnen**, **Kritiker**, **Gradient** (REINFORCE) und **Zufallssuche**. Welches braucht die wenigsten Schritte? Hier stehen sieben Lagen
nebeneinander, mit gemessenen Läufen.

**Die kurze Antwort für diese Wagen:** Ohne Stellgrenze kommt das Modell in allen sechs gemessenen Lagen zuerst an, auch bei sättigendem Antrieb.
Dort ändert die Lage den zweiten Platz: Beim Start mit K = 0 und bei Sättigung fällt der Kritiker hinter den Gradienten. An der engen Stellgrenze
|u| ≤ 0,2 hält mit den je Schrittzahl gewählten Einstellungen keines der Verfahren das Ziel dauerhaft; der Gradient kommt knapp heran.
"""
)

with st.expander("So funktioniert der Vergleich", expanded=True):
    st.markdown(
        """
1. **Die Strecke.** Ein Wagen soll an den Ort 0 und dort stehen bleiben. Die Stellgröße u ist seine Beschleunigung, eine **stetige Aktion**:
   jede Zahl ist erlaubt (außer in der Lage mit enger Stellgrenze). Dazu kommt eine Störung, die der Wagen nicht kennt.
2. **Die Regel.** Gelernt wird eine lineare Regel u = −K·x: aus Ort und Geschwindigkeit x wird die Beschleunigung berechnet. Die Zahlen in K heißen
   **Gewichte**. Ein Wagen hat 2 Gewichte, vier Wagen haben 32.
3. **Die Messgröße J/J\\*.** J sind die mittleren Kosten der gelernten Regel je Schritt, J\\* die der besten Regel der Lage (mit Stellgrenze oder
   Sättigung nur der besten gefundenen Regel). 1,00 heißt so gut wie diese, 1,10 heißt 10 % teurer. Ein Lauf zählt als **weggelaufen**, wenn seine
   Regel den Wagen nicht hält, mit Stellgrenze oder Sättigung erst, wenn sie mehr als das Hundertfache von J\\* kostet. Auch eine nicht schätzbare
   Regel zählt so.
4. **Die Schritte.** Jedes Verfahren bekommt gleich viele Schritte in der Umgebung. Die Kosten, die beim Lernen entstehen, werden nicht gezählt.
5. **Warum 90 %.** Ein Median würde die weggelaufenen Läufe verstecken, ein Mittelwert wäre schon bei einem einzigen unendlich. Gezeigt wird
   deshalb **q90**: 90 % der Läufe sind höchstens so teuer. Als „angekommen“ gilt eine Schrittzahl, ab der q90 bei allen größeren Schrittzahlen höchstens 1,10 bleibt.
"""
    )

st.caption("🔗 Die Adresszeile spiegelt Ihre Konfiguration wider. Einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    lage = st.selectbox("Lage", C.LAGEN, format_func=C.LAGE_NAMEN.get, key="lage", help="Die Strecke, um die es geht.")
    budget = st.select_slider("Schritte je Lauf (Experiment 1)", C.BUDGET_STUFEN, format_func=ev.ganz, key="budget",
                              help="Schritte in der Umgebung, die jedes Verfahren bekommt.")
    st.markdown("**Ein Lauf zum Anschauen**")
    bsp_budget = st.select_slider("Schritte (Beispiel)", C.BEISPIEL_BUDGETS, format_func=ev.ganz, key="bsp_budget")
    seed = st.number_input("Zufalls-Seed (Beispiel)", *bounds("seed"), key="seed", step=1)
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

lg = L.lage(lage)

# --- Wachsendes Beispiel ---------------------------------------------------------------------------------------------------------------------

st.markdown("## 🧩 Ein Lauf zum Anschauen")
st.markdown(f"**{C.LAGE_NAMEN[lage]}.** {C.LAGE_ERKLAERUNG[lage]}")
gelernt = _beispiel(lage, bsp_budget, int(seed))
K_opt = w.riccati(lg.strecke)[1]
if lage == "saett":
    K_ref, ref_name = np.array(C.K_BESTE_SAETT), "beste lineare Regel"
elif lage == "grenze":
    K_ref, ref_name = K_opt, "beste Regel ohne Grenze, abgeschnitten"
else:
    K_ref, ref_name = K_opt, "beste Regel K*"
st.table(
    [
        {
            "Verfahren": name(lage, g.verfahren),
            "So werden die Schritte verbraucht": B.budgetrechnung(bsp_budget, g.verfahren, g.cfg),
            "Gelernte Gewichte K": ("(" + " ; ".join(ev.komma(float(x)) for x in g.K[0]) + ")" if lg.strecke.n == 2 else f"{g.K.size} Gewichte")
            if np.all(np.isfinite(g.K)) else "nicht schätzbar",
            "J/J*": ev.jj(g.ratio),
        }
        for g in gelernt
    ]
)
fahrten = {"optimum": B.fahrt(lage, K_ref, int(seed)), "start": B.fahrt(lage, lg.K0, int(seed))}
for g in gelernt:
    if np.all(np.isfinite(g.K)):
        fahrten[g.verfahren] = B.fahrt(lage, g.K, int(seed))
hoehe = float(max(4.0, np.ceil(1.5 * np.abs(fahrten["optimum"][:, 0]).max())))
st.plotly_chart(
    figur_fahrt(fahrten, {**namen_fuer(lage), "optimum": ref_name, "start": "Startregel"},
                {**C.FARBE, "optimum": C.FARBE_OPT, "start": C.FARBE_GRAU}, hoehe),
    width="stretch", key="bild_fahrt",
)
st.caption(
    "Ort des ersten Wagens ohne Erkundungsrauschen, alle Regeln mit denselben Störungen. Ein einzelner Lauf zeigt nur, wie eine gelernte Regel "
    "aussieht; wie oft ein Verfahren gut ankommt, zeigen die Experimente unten."
)

st.markdown("---")

# --- Experiment 1 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Welches Verfahren für meine Lage?")
st.caption(f"Lage und Schritte aus der Seitenleiste. {C.LAEUFE_MESSEN} Läufe je Verfahren, Zufalls-Seeds {', '.join(map(str, C.SEEDS_MESSEN))}. "
           "Die Einstellungen jedes Verfahrens wurden für diese Lage und Schrittzahl auf einem eigenen Zufalls-Seed gewählt (beim Kritiker über "
           f"{ev.ganz(C.KRITIKER_ABSTIMMEN_BIS)} Schritten gilt die Wahl von {ev.ganz(C.KRITIKER_ABSTIMMEN_BIS)}).")
zeilen_e1 = D.kennzahlen_bei(lage, budget)
kategorie, ampel, text_e1 = ev.verdict_e1(zeilen_e1)
getattr(st, ampel)(text_e1)
st.table(
    [
        {
            "Verfahren": name(lage, v),
            "Median J/J*": ev.jj(z[0]["median"]),
            "q90 J/J*": ev.jj(z[0]["q90"]),
            "weggelaufen": ev.anteil(z[0]["instabil"]),
            f"q90 auf Seed {C.SEEDS_MESSEN[1]} / {C.SEEDS_MESSEN[2]}": f"{ev.jj(z[1]['q90'])} / {ev.jj(z[2]['q90'])}",
            "gewählte Einstellung": ev.einstellung_text(v, D.eintrag(lage, v, budget)["cfg"]),
        }
        for v, z in zeilen_e1.items()
    ]
)
st.plotly_chart(figur_punkte({v: D.eintrag(lage, v, budget)["werte"] for v in zeilen_e1}, namen_fuer(lage), C.FARBE), width="stretch",
                key="bild_punkte")
st.caption(f"Ein Punkt je Lauf (Zufalls-Seed {C.SEEDS_MESSEN[0]}), Strich: q90. Oben die weggelaufenen Läufe.")

pdf_schluessel = (lage, budget)
if st.button("📄 PDF erstellen", key="pdf_knopf"):
    zeilen_pdf = [("Lage", C.LAGE_NAMEN[lage]), ("Schritte je Lauf", ev.ganz(budget))]
    zeilen_pdf += [(name(lage, v), f"Median J/J* {ev.jj(z[0]['median'])}, q90 {ev.jj(z[0]['q90'])}, weggelaufen {ev.anteil(z[0]['instabil'])}")
                   for v, z in zeilen_e1.items()]
    hinweis = ("Demo von Sebastian Hanisch, sebastianhanisch.net. Die Zahlen gelten für diese Strecke, diese Schrittzahl, die Zufalls-Seeds und "
               "das Abstimmgitter der Demo.")
    st.session_state["pdf"] = (bericht("Welches Verfahren wann?", zeilen_pdf, [text_e1], hinweis), pdf_schluessel)
if st.session_state.get("pdf", (None, None))[1] == pdf_schluessel:
    st.download_button("📥 PDF herunterladen", st.session_state["pdf"][0], file_name="welches-verfahren.pdf", mime="application/pdf",
                       key="pdf_laden")

st.markdown("---")

# --- Experiment 2 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Lernkurven")
kurve = st.radio("Was die Kurve zeigt", ("q90", "median"), format_func={"q90": "q90 (90 % der Läufe sind höchstens so teuer)", "median": "Median"}.get,
                 horizontal=True, key="kurve")
zeilen_lage = {v: D.zeilen(lage, v) for v in L.verfahren_liste(lage)}
schwellen_lage = D.schwellen(lage)
kategorie, ampel, text_e2 = ev.verdict_e2(schwellen_lage)
getattr(st, ampel)(text_e2)
st.plotly_chart(figur_kurven(zeilen_lage, namen_fuer(lage), C.FARBE, kurve), width="stretch", key="bild_kurven")
st.table(
    [
        {"Verfahren": name(lage, v), **{f"ab Schritten (Seed {seed_})": ev.schritte_text(s[i]) for i, seed_ in enumerate(C.SEEDS_MESSEN)}}
        for v, s in schwellen_lage.items()
    ]
)
st.caption("Schrittzahl, ab der q90 von J/J* bei allen größeren Schrittzahlen höchstens 1,10 bleibt. Die Schrittzahlen liegen auf einem groben "
           "Raster (Faktor 2): feinere Unterschiede sieht man nicht.")

st.markdown("---")

# --- Experiment 3 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Wann kippt die Reihenfolge?")
c1, c2 = st.columns(2)
lage_a = c1.selectbox("Lage A", C.LAGEN, format_func=C.LAGE_NAMEN.get, key="lage_a")
lage_b = c2.selectbox("Lage B", C.LAGEN, format_func=C.LAGE_NAMEN.get, key="lage_b")
sa, sb = D.schwellen_hauptverfahren(lage_a), D.schwellen_hauptverfahren(lage_b)
kategorie, ampel, text_e3 = ev.verdict_e3(sa, sb, lage_a, lage_b)
getattr(st, ampel)(text_e3)
st.table(
    [
        {"Verfahren": C.VERFAHREN_NAMEN[v], f"A: {C.LAGE_KURZ[lage_a]}": ev.schritte_text(sa[v][0]), f"B: {C.LAGE_KURZ[lage_b]}": ev.schritte_text(sb[v][0])}
        for v in C.VERFAHREN
    ]
)
st.caption(f"Schritte bis q90 dauerhaft höchstens 1,10, Zufalls-Seed {C.SEEDS_MESSEN[0]}. Unter der Stellgrenze steht hier der Kritiker mit "
           "ungekapptem Ziel; die gekappte Fassung steht in Experiment 2.")

st.markdown("---")

# --- Experiment 4 ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Welche Fragen führen zur Wahl?")
f1, f2, f3 = st.columns(3)
form = f1.radio("Ist die Form der Strecke bekannt (linear)?", ("ja", "nein"), horizontal=True, key="form")
start = f2.radio("Ist der Start stabil?", ("ja", "nein"), horizontal=True, key="start")
eng = f3.radio("Ist die Stellgrenze eng?", ("ja", "nein"), horizontal=True, key="eng")
lage_q = ev.lage_zu_fragen(form, start, eng)
schwellen_q = D.schwellen(lage_q) if lage_q else None
kategorie, ampel, text_e4 = ev.verdict_e4(lage_q, schwellen_q)
getattr(st, ampel)(text_e4)
if lage_q:
    st.caption(f"Dazu gemessen: {C.LAGE_NAMEN[lage_q]}. „Form nicht bekannt“ ist hier nur ein Fall: ein sättigender Antrieb. Von den drei Fragen "
               "ändert in den gemessenen Fällen nur die enge Grenze die Empfehlung.")
    st.table([{"Verfahren": name(lage_q, v), "Schritte bis q90 ≤ 1,10": ev.schritte_text(s[0])} for v, s in schwellen_q.items()])

st.markdown("---")

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| Die Regel ist linear in x | Alle vier Verfahren lernen nur solche Regeln. Unter der Stellgrenze ist der Vergleichswert die beste gefundene Gitterregel, und die ist nicht linear. |
| Die Strecke hat die Form x' = A x + B u + Störung | Modell und Kritiker nutzen die Form. Bei Sättigung kommt das Modell nur mit kleiner Erkundung früh an (gewählt σ = 0,1; ab σ = 1 erreicht es 1,10 bis 64 000 Schritte nicht), der Kritiker fällt hinter den Gradienten. Außer Stellgrenze und Sättigung sind keine Nichtlinearitäten gemessen. |
| Der Start ist stabil | Beim Start mit K = 0 erreicht der Kritiker das Ziel bis 64 000 Schritte nicht; Modell, Gradient und Zufallssuche erreichen es. |
| Die Zustände sind vollständig messbar | Nicht untersucht: kein Verfahren hier hat verrauschte oder fehlende Messungen. |
| Die Einstellungen lassen sich auf einem eigenen Zufalls-Seed wählen | Die Kosten dieser Wahl (viele Versuche) stehen in keiner Schrittzahl. |
| Lernkosten zählen nicht | Wer beim Lernen Schaden fürchtet, braucht einen anderen Vergleich. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Ein Zustand $x_t$ ist eine Liste von Zahlen (hier Ort und Geschwindigkeit), eine Regel $K$ eine Tabelle von Gewichten.
$x^\top Q x$ heißt: die Quadrate der Zustände, gewichtet mit $Q$. Mehr braucht man für die Formeln nicht.

| Zeichen | Bedeutung |
|---|---|
| $x_t$ | Zustand zur Zeit $t$ (je Wagen Ort und Geschwindigkeit) |
| $u_t$ | Stellgröße (je Wagen eine Zahl) |
| $A, B$ | Strecke: wie Zustand und Stellgröße den nächsten Zustand bestimmen |
| $w_t, s$ | zufällige Störung und ihre Stärke |
| $Q, R$ | Gewichte der Kosten (hier Einheitsmatrizen) |
| $K$ | die gelernte Regel |
| $J(K)$, $J^*$ | mittlere Kosten je Schritt der Regel $K$ und der besten Regel |

**Strecke und Kosten.** $x_{t+1} = A x_t + B\,(u_t + s\,w_t)$ mit $w_t$ normalverteilt, $u_t = -K x_t$,
$J(K) = \lim_{T\to\infty} \tfrac1T \sum_t \mathbb E\,[x_t^\top Q x_t + u_t^\top R u_t]$.

**Sättigender Antrieb.** $x_{t+1} = A x_t + B\,(\sigma(u_t) + s\,w_t)$ mit $\sigma(u) = u/\sqrt{1+u^2}$; in die Kosten geht die befohlene Stellgröße $u_t$ ein.

**Enge Stellgrenze.** $u_t = \mathrm{clip}(-K x_t,\,-0{,}2,\,0{,}2)$; in Strecke und Kosten geht die abgeschnittene Stellgröße ein.

**Die vier Verfahren.**
*Modell:* Daten $(x_t, u_t, x_{t+1})$ sammeln, $[A\;B]$ mit kleinsten Quadraten schätzen, Riccati-Gleichung lösen.
*Kritiker:* eine quadratische Bewertung $Q(x,u)$ aus den Daten schätzen (LSTD), dann $K = H_{uu}^{-1} H_{ux}$.
*REINFORCE:* die Regel mit Rauschen $\sigma$ ausführen und $K$ entlang des geschätzten Gradienten verschieben. In Anlehnung an Williams (1992): Restkosten je Schritt, Basislinie aus demselben Stapel, normierte, natürliche oder gekappte Schritte; die Sätze der Arbeit werden nicht in Anspruch genommen.
*Zufallssuche:* $K$ in zufällige Richtungen verschieben, die Versuche vergleichen, in die besten Richtungen schreiten.

**Literatur.** Die Verfahren und ihre Quellen stehen in den Demos der Reihe, die diese hier zusammenführt.
"""
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

sync_query_params({k: st.session_state[k] for k in SETTING_SPECS})
