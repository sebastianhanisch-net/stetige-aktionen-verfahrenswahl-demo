"""Kennzahlen, Schwellen und Verdikte als reine Funktionen (keine Oberfläche, keine Rechnung der Verfahren).

Alle Verdikte bekommen die Kennzahlen je Zufalls-Seed als Liste (erster Eintrag: der angezeigte Seed). Ein Urteil gilt nur, wenn es auf allen
Seeds gilt; sonst sagt der Text, dass es am Zufalls-Seed hängt."""

import math

import sav_constants as C

INF = float("inf")


# ------------------------------------------------------------------ Schreibweisen

def ganz(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


def komma(x: float, stellen: int = 2) -> str:
    return f"{x:.{stellen}f}".replace(".", ",")


def wert(x) -> float:
    """None (unendlich im JSON) als inf."""
    return INF if x is None else float(x)


def jj(x) -> str:
    """J/J* für Anzeige: drei Stellen; große Werte gerundet; unendlich als „weggelaufen“."""
    x = wert(x)
    if not math.isfinite(x):
        return "weggelaufen"
    if x >= 100:
        return ganz(round(x))
    if x >= 10:
        return komma(x, 1)
    return komma(x, 3)


def anteil(x: float) -> str:
    return f"{round(100 * x)} %"


def liste_und(namen: list) -> str:
    return namen[0] if len(namen) == 1 else ", ".join(namen[:-1]) + " und " + namen[-1]


def schritte_text(n) -> str:
    """Schwelle in Worten: None heißt bis zum größten gemessenen Budget nicht erreicht, das kleinste Budget ist nur ein Höchstwert."""
    if n is None:
        return f"nie bis {ganz(C.BUDGETS[-1])}"
    if n == C.BUDGETS[0]:
        return f"höchstens {ganz(n)}"
    return ganz(n)


def dez(x: float) -> str:
    """Einstellwert ohne überflüssige Nullen: 0.03 -> „0,03“, 1.0 -> „1“."""
    return f"{x:g}".replace(".", ",")


def einstellung_text(verfahren: str, cfg: dict) -> str:
    """Die gewählte Einstellung in Worten."""
    if verfahren == "modell":
        return f"Erkundung σ {dez(cfg['sigma_e'])}, Versuche zu {cfg['T']} Schritten"
    if verfahren in ("kritiker", "kritiker_gekappt"):
        return f"σ {dez(cfg['sigma_e'])}, neue Regel alle {cfg['jede']} Schritte, Versuche zu {cfg['t_ep']}"
    if verfahren == "reinforce":
        art = "normierter Schritt" if cfg["schritt"] == "norm" else "natürlicher Schritt"
        basis = "" if cfg["basis"] == "quad" else ", Basislinie je Zeit"
        return f"σ {dez(cfg['sigma'])}, {art} {dez(cfg['alpha'])}, Episoden zu {cfg['T']}{basis}"
    assert verfahren == "suche"
    return (f"Schrittweite {dez(cfg['alpha'])}, Versuchsgröße {dez(cfg['nu'])}, {cfg['N']} Richtungen (beste {cfg['b']}), "
            f"Versuche zu {cfg['T']}")


# ------------------------------------------------------------------ Schwellen

def erste_schwelle(q90: dict, schwelle: float = C.SCHWELLE):
    """Kleinstes Budget, ab dem q90 auch für alle größeren Budgets höchstens `schwelle` ist; sonst None."""
    budgets = sorted(q90)
    for i, b in enumerate(budgets):
        if all(wert(q90[x]) <= schwelle for x in budgets[i:]):
            return b
    return None


def schwellen_je_seed(zeilen: dict, schwelle: float = C.SCHWELLE, feld: str = "mess") -> list:
    """`zeilen`: {str(budget): {feld: [kz je Seed]}}. Rückgabe: Schwelle je Seed (Budget oder None)."""
    n_seeds = len(next(iter(zeilen.values()))[feld])
    return [erste_schwelle({int(b): z[feld][s]["q90"] for b, z in zeilen.items()}, schwelle) for s in range(n_seeds)]


def _s(n) -> float:
    return INF if n is None else float(n)


# ------------------------------------------------------------------ E1: Welches Verfahren für meine Lage?

def verdict_e1(zeilen: dict) -> tuple:
    """`zeilen`: {verfahren: [kz je Seed]} bei einem Budget. Rückgabe (Kategorie, Ampel, Text).

    Verglichen wird q90 (der Wert, unter dem 90 % der Läufe liegen), weil auch die Schwelle am q90 hängt. „Vorn“: q90 − 1 höchstens halb so groß
    wie beim nächsten, auf allen Zufalls-Seeds. „Gleichauf“: die beiden besten höchstens bei 1,02 oder weniger als Faktor 2 auseinander.
    J* ist der Vergleichswert der Lage (mit Stellgrenze oder Sättigung nur die beste gefundene Regel, kein bewiesenes Optimum)."""
    q = {name: [wert(z["q90"]) for z in kzs] for name, kzs in zeilen.items()}
    seeds = len(next(iter(q.values())))
    reihe = sorted(q, key=lambda n: q[n][0])
    a, b = reihe[0], reihe[1]
    namen = dict(C.VERFAHREN_NAMEN)
    if "kritiker_gekappt" in q:
        namen["kritiker"] = "Kritiker (Ziel ungekappt)"
    na, nb = namen[a], namen[b]
    med = sorted(zeilen, key=lambda n: wert(zeilen[n][0]["median"]))[0]
    zusatz = ""
    if med != a and wert(zeilen[med][0]["median"]) < wert(zeilen[a][0]["median"]):
        zusatz = f" Nach dem Median läge dagegen {namen[med]} vorn ({jj(zeilen[med][0]['median'])})."
    if q[a][0] > C.SCHWELLE:
        erster = C.SEEDS_MESSEN[0]
        andere = [f"{namen[n]} auf Zufalls-Seed {C.SEEDS_MESSEN[s]} (q90 {jj(q[n][s])})"
                  for s in range(1, seeds) for n in q if q[n][s] <= C.SCHWELLE]
        if andere:
            zusatz = f" Das hängt am Zufalls-Seed: 1,10 erreicht {liste_und(andere)}." + zusatz
        if not math.isfinite(q[a][0]):
            return ("keines", "error", f"Keines erreicht 1,10 (Zufalls-Seed {erster}): bei allen ist q90 unendlich, es laufen also mehr als 10 % "
                                       f"der Läufe weg." + zusatz)
        gleichauf = [namen[n] for n in reihe if q[n][0] == q[a][0]]
        naechste = (f"Am nächsten kommt {na} (q90 {jj(q[a][0])})." if len(gleichauf) == 1
                    else f"Am nächsten kommen gleichauf {liste_und(gleichauf)} (q90 {jj(q[a][0])}).")
        return ("keines", "warning", f"Keines erreicht 1,10 mit diesem Budget (Zufalls-Seed {erster}). {naechste}" + zusatz)
    if all(q[b][s] <= C.GLEICH_BIS and q[a][s] <= C.GLEICH_BIS for s in range(seeds)):
        return ("gleich", "info", f"Gleichauf: {na} und {nb} liegen beide höchstens 2 % über J* (q90 {jj(q[a][0])} und {jj(q[b][0])})." + zusatz)
    halb = [max(q[a][s] - 1.0, 0.0) <= 0.5 * max(q[b][s] - 1.0, 0.0) and q[a][s] <= C.SCHWELLE for s in range(seeds)]
    if all(halb):
        return ("vorn", "success",
                f"Vorn: {na} (q90 {jj(q[a][0])}). Sein Abstand zu J* ist auf allen {seeds} Zufalls-Seeds höchstens halb so groß wie "
                f"der von {nb} (q90 {jj(q[b][0])})." + zusatz)
    if halb[0]:
        werte = f"(Zufalls-Seed {C.SEEDS_MESSEN[0]}: q90 {jj(q[a][0])} gegen {jj(q[b][0])} bei {nb})"
        if not all(q[a][s] < q[n][s] for n in q if n != a for s in range(seeds)):
            text = f"{na} liegt auf Zufalls-Seed {C.SEEDS_MESSEN[0]} vorn (q90 {jj(q[a][0])} gegen {jj(q[b][0])} bei {nb}), aber nicht auf allen " \
                   f"{seeds} Zufalls-Seeds."
        elif all(q[a][s] <= C.SCHWELLE for s in range(seeds)):
            text = f"{na} liegt auf allen {seeds} Zufalls-Seeds vorn {werte}, aber nicht überall mit höchstens halb so großem Abstand zu J* wie {nb}."
        else:
            text = f"{na} liegt auf allen {seeds} Zufalls-Seeds vorn {werte}, erreicht 1,10 aber nicht auf allen."
        return ("unsicher", "info", text + zusatz)
    return ("gleich", "info",
            f"Kein klarer Vorsprung: {na} (q90 {jj(q[a][0])}) und {nb} (q90 {jj(q[b][0])}) liegen weniger als um den Faktor 2 im Abstand zu J* "
            f"auseinander." + zusatz)


# ------------------------------------------------------------------ E2: Lernkurven

def verdict_e2(schwellen: dict) -> tuple:
    """`schwellen`: {verfahren: [Schwelle je Seed]}. Reihenfolge nach dem ersten Seed."""
    erst = {n: s[0] for n, s in schwellen.items()}
    erreicht = sorted((n for n in erst if erst[n] is not None), key=lambda n: erst[n])
    nie = [n for n in erst if erst[n] is None]
    if not erreicht:
        return ("keines", "error", f"Keine Kurve bleibt dauerhaft unter 1,10: bis {ganz(C.BUDGETS[-1])} Schritte erreicht das Ziel keines "
                                   f"(q90, Zufalls-Seed {C.SEEDS_MESSEN[0]}).")
    teile = [f"{C.VERFAHREN_KURZ[n]} ab {schritte_text(erst[n])}" for n in erreicht]
    text = f"Dauerhaft unter 1,10 (q90, Zufalls-Seed {C.SEEDS_MESSEN[0]}): {liste_und(teile)} Schritte."
    if nie:
        text += f" Nie bis {ganz(C.BUDGETS[-1])}: {liste_und([C.VERFAHREN_KURZ[n] for n in nie])}."
    if any(len(set(map(str, s))) > 1 for s in schwellen.values()):
        text += " Die Zahlen schwanken je nach Zufalls-Seed (Tabelle unten)."
    return ("alle" if not nie else "teils", "success" if not nie else "info", text)


# ------------------------------------------------------------------ E3: Wann kippt die Reihenfolge?

def vertauscht(a: dict, b: dict) -> list:
    """Paare (x, y), bei denen x in Lage A früher ankommt als y, in Lage B aber später („nie“ zählt als unendlich)."""
    namen = [n for n in a if n in b]
    return [(x, y) for x in namen for y in namen if _s(a[x]) < _s(a[y]) and _s(b[x]) > _s(b[y])]


def verdict_e3(a: dict, b: dict, lage_a: str, lage_b: str) -> tuple:
    """`a`, `b`: {verfahren: [Schwelle je Seed]} der beiden Lagen."""
    if lage_a == lage_b:
        return ("gleiche_lage", "info", "Zweimal dieselbe Lage: wählen Sie eine zweite, um zu sehen, ob die Reihenfolge kippt.")
    seeds = len(next(iter(a.values())))
    je_seed = [vertauscht({n: s[i] for n, s in a.items()}, {n: s[i] for n, s in b.items()}) for i in range(seeds)]
    dauerhaft = [p for p in je_seed[0] if all(p in liste for liste in je_seed)]
    kurz = C.LAGE_KURZ
    if dauerhaft:
        x, y = dauerhaft[0]
        mehr = f" Dasselbe Bild bei {len(dauerhaft) - 1} weiteren Paaren." if len(dauerhaft) > 2 else (" Dasselbe bei einem weiteren Paar." if len(dauerhaft) == 2 else "")
        return ("kippt", "warning",
                f"Die Reihenfolge kippt: in „{kurz[lage_a]}“ braucht {C.VERFAHREN_KURZ[x]} weniger Schritte als {C.VERFAHREN_KURZ[y]}, in "
                f"„{kurz[lage_b]}“ mehr (auf allen {seeds} Zufalls-Seeds).{mehr}")
    if je_seed[0]:
        x, y = je_seed[0][0]
        return ("unsicher", "info",
                f"Auf Zufalls-Seed {C.SEEDS_MESSEN[0]} kippt die Reihenfolge ({C.VERFAHREN_KURZ[x]} gegen {C.VERFAHREN_KURZ[y]}), aber nicht auf "
                f"allen {seeds} Zufalls-Seeds.")
    for schwellen, lage in ((a, lage_a), (b, lage_b)):
        if all(all(s is None for s in werte) for werte in schwellen.values()):
            return ("keines", "error", f"In „{kurz[lage]}“ erreicht bis {ganz(C.BUDGETS[-1])} Schritte kein Verfahren 1,10 dauerhaft: es gibt dort "
                                       f"keine Reihenfolge.")
    return ("bleibt", "success",
            f"Die Reihenfolge bleibt: kein Paar tauscht auf Zufalls-Seed {C.SEEDS_MESSEN[0]} die Plätze (Gleichstände können sich verschieben).")


# ------------------------------------------------------------------ E4: Fragen zur Wahl

FRAGEN_LAGE = {("ja", "ja", "nein"): "grund", ("nein", "ja", "nein"): "saett", ("ja", "nein", "nein"): "start0", ("ja", "ja", "ja"): "grenze"}


def lage_zu_fragen(form: str, start: str, eng: str):
    """Die gemessene Lage zu den drei Antworten, None wenn diese Kombination nicht gemessen ist."""
    return FRAGEN_LAGE.get((form, start, eng))


def verdict_e4(lage, schwellen: dict | None) -> tuple:
    """`schwellen`: {verfahren: [Schwelle je Seed]} der zur Antwort passenden Lage (None, wenn nicht gemessen)."""
    if lage is None:
        return ("nicht_gemessen", "info", "Diese Kombination ist nicht gemessen: gemessen sind nur der Grundfall und je eine einzelne Abweichung davon. "
                                          "Keine Empfehlung.")
    erreicht = {n: s for n, s in schwellen.items() if any(x is not None for x in s)}
    if not erreicht:
        return ("keine", "error", f"Keine Empfehlung: kein Verfahren erreicht 1,10 dauerhaft bis {ganz(C.BUDGETS[-1])} Schritte.")
    seeds = len(next(iter(schwellen.values())))
    schnellste = []
    for i in range(seeds):
        kleinste = min((_s(s[i]) for s in erreicht.values()), default=INF)
        for n, s in erreicht.items():
            if math.isfinite(kleinste) and _s(s[i]) == kleinste and n not in schnellste:
                schnellste.append(n)
    immer = all(s[i] is not None for n, s in erreicht.items() if n in schnellste for i in range(seeds))
    if len(schnellste) == 1 and immer:
        n = schnellste[0]
        return ("eines", "success",
                f"{C.VERFAHREN_NAMEN[n]} kommt am schnellsten an (ab {schritte_text(erreicht[n][0])} Schritten, Zufalls-Seed {C.SEEDS_MESSEN[0]}; "
                f"Demo „{C.NACHBARDEMO[n]}“).")
    namen = liste_und([C.VERFAHREN_KURZ[n] for n in schnellste])
    if not immer:
        return ("unsicher", "warning",
                f"Keine sichere Empfehlung: {namen} kommt am schnellsten an, erreicht 1,10 aber nicht auf allen {seeds} Zufalls-Seeds dauerhaft.")
    return ("mehrere", "info", f"Keine eindeutige Empfehlung: am schnellsten sind je nach Zufalls-Seed oder gleichauf {namen}.")
