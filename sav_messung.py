"""Abstimmgitter, Abstimmung und Messung der vier Verfahren je Lage (Erzeuger: `tools/sav_erzeugen.py`, Stichproben in den Tests).

Je Lage und Schrittzahl wird jede Einstellung des Gitters auf dem Zufalls-Seed 500 mit 16 Läufen gerechnet (mehrere Einstellungen mit denselben
Würfen nebeneinander). Gewählt wird wie in der Reihe: zuerst höchstens 20 % weggelaufene Läufe, dann kleinster Median, dann kleinstes q90.
Zusätzlich wird die Wahl nach q90 statt Median gemessen, um zu sehen, ob die Schwellen an dieser Regel hängen. Gemessen wird auf den
Zufalls-Seeds 1000, 2000 und 3000 mit je 32 Läufen."""

import numpy as np

import sav_constants as C
import sav_lagen as L
import sav_verfahren as v


def gitter(lage_key: str, verfahren: str) -> list:
    """Gruppen [(feste Werte, [veränderliche Werte je Einstellung], höchstes Budget)]; eine Gruppe wird in einem Zug gerechnet."""
    groesse = C.LAGE_WAGEN[lage_key]
    oben = C.BUDGETS[-1]
    oben_kritiker = C.KRITIKER_ABSTIMMEN_BIS
    if verfahren == "suche":
        return [(dict(N=N, b=b, T=T), [dict(alpha=a, nu=nu) for a in C.SUCHE_ALPHA for nu in C.SUCHE_NU], oben)
                for N, b in C.SUCHE_NB for T in C.EPISODENLAENGEN]
    if verfahren == "reinforce":
        basen = ("quad", "zeit") if groesse <= 2 else ("zeit",)
        gruppen = []
        for art in ("norm", "natur"):
            for basis in basen:
                for T in C.EPISODENLAENGEN:
                    fest = dict(schritt=art, basis=basis, T=T, E=C.REINFORCE_E, dmax=None if art == "norm" else C.REINFORCE_DMAX)
                    var = [dict(sigma=s, alpha=a) for s in C.REINFORCE_SIGMA for r, a in C.REINFORCE_ARTEN if r == art]
                    gruppen.append((fest, var, oben))
        return gruppen
    if verfahren == "kritiker":
        jede = C.KRITIKER_JEDE_VIER if groesse == 4 else C.KRITIKER_JEDE
        return [(dict(jede=j, t_ep=T), [dict(sigma_e=s) for s in C.KRITIKER_SIGMA], oben_kritiker) for j in jede for T in C.KRITIKER_EPISODEN]
    if verfahren == "kritiker_gekappt":
        klein = [(dict(jede=j, t_ep=50), [dict(sigma_e=s) for s in C.GEKAPPT_SIGMA], C.GEKAPPT_KLEIN) for j in C.GEKAPPT_JEDE_KLEIN]
        gross = [(dict(jede=j, t_ep=50), [dict(sigma_e=s) for s in C.GEKAPPT_SIGMA], oben_kritiker) for j in C.GEKAPPT_JEDE_GROSS]
        return klein + gross
    assert verfahren == "modell"
    return [(dict(T=T), [dict(sigma_e=s) for s in C.MODELL_SIGMA], oben) for T in C.EPISODENLAENGEN]


def kz(werte) -> dict:
    """Median, q90 und Anteil weggelaufen; unendlich als None (JSON)."""
    z = v.kennzahlen(werte)
    return {a: (round(float(b), 6) if np.isfinite(b) else None) for a, b in z.items()}


def _zahl(x):
    return 1e300 if x is None else x


def schluessel(z: dict, regel: str) -> tuple:
    """Sortierschlüssel der Abstimmung: höchstens 20 % weggelaufen, dann `regel` (median oder q90), dann die andere Kennzahl."""
    erst, dann = ("median", "q90") if regel == "median" else ("q90", "median")
    return (z["instabil"] > 0.2, _zahl(z[erst]), _zahl(z[dann]))


def abstimmen(lage_key: str, verfahren: str, budgets=C.BUDGETS, melde=None) -> tuple[list, list]:
    """Alle Einstellungen auf dem Abstimm-Seed. Rückgabe: (Einstellungen, [{budget: Kennzahlen}]) in Gitterreihenfolge."""
    lg = L.lage(lage_key)
    configs, ergebnisse = [], []
    for fest, variabel, oben in gitter(lage_key, verfahren):
        bs = [b for b in budgets if b <= oben]
        if not bs:
            continue
        n_cfg = len(variabel)
        laeufe = np.tile(np.arange(C.LAEUFE_ABSTIMMEN), n_cfg)
        kw = dict(fest)
        for name in variabel[0]:
            spalte = np.repeat(np.array([c[name] for c in variabel], dtype=np.float64), C.LAEUFE_ABSTIMMEN)
            if name == "alpha":
                spalte = spalte[:, None, None]
            elif name == "nu":
                spalte = spalte[:, None, None, None]
            kw[name] = spalte
        if verfahren == "kritiker_gekappt":                     # die gekappte Fassung nimmt eine Streuung je Aufruf
            aus = {b: [] for b in bs}
            for c in variabel:
                teil = L.lernen(lg, verfahren, bs, np.arange(C.LAEUFE_ABSTIMMEN), C.SEED_ABSTIMMEN, {**fest, **c})
                for b in bs:
                    aus[b].append(teil[b])
            aus = {b: np.concatenate(aus[b]) for b in bs}
        else:
            aus = L.lernen(lg, verfahren, bs, laeufe, C.SEED_ABSTIMMEN, kw)
        alle = L.bewerten(lg, np.concatenate([aus[b] for b in bs]), C.ABSTIMM_SIM).reshape(len(bs), -1)
        for i, c in enumerate(variabel):
            configs.append({**fest, **c})
            ergebnisse.append({b: kz(alle[j][i * C.LAEUFE_ABSTIMMEN:(i + 1) * C.LAEUFE_ABSTIMMEN]) for j, b in enumerate(bs)})
        if melde:
            melde(f"{lage_key} {verfahren} {fest}")
    return configs, ergebnisse


def abstimm_budget(ergebnisse: list, budget: int) -> int:
    """Die Schrittzahl, auf der für `budget` gewählt wird: sie selbst oder die größte, die abgestimmt wurde."""
    gerechnet = {b for e in ergebnisse for b in e}
    return budget if budget in gerechnet else max(b for b in gerechnet if b < budget)


def waehlen(ergebnisse: list, budget: int, regel: str) -> int:
    """Nummer der besten Einstellung für dieses Budget (nur Einstellungen, die bis dorthin gerechnet wurden)."""
    b = abstimm_budget(ergebnisse, budget)
    moeglich = [i for i, e in enumerate(ergebnisse) if b in e]
    return min(moeglich, key=lambda i: schluessel(ergebnisse[i][b], regel))


def messen(lage_key: str, verfahren: str, cfg: dict, budgets, seed: int, laeufe: int = C.LAEUFE_MESSEN) -> dict:
    """{budget: J/J* je Lauf} mit fester Einstellung."""
    lg = L.lage(lage_key)
    aus = L.lernen(lg, verfahren, list(budgets), np.arange(laeufe), seed, cfg)
    alle = L.bewerten(lg, np.concatenate([aus[b] for b in budgets])).reshape(len(budgets), -1)
    return {b: alle[j] for j, b in enumerate(budgets)}


def messen_je_wahl(lage_key: str, verfahren: str, configs: list, wahl: dict, seed: int) -> dict:
    """{budget: J/J* je Lauf}: jede gewählte Einstellung wird in einem Zug bis zu ihrer größten Schrittzahl gerechnet."""
    je_cfg: dict = {}
    for b, i in wahl.items():
        je_cfg.setdefault(i, []).append(b)
    out = {}
    for i, bs in sorted(je_cfg.items()):
        out.update(messen(lage_key, verfahren, configs[i], sorted(bs), seed))
    return out


def abstimmen_und_messen(lage_key: str, verfahren: str, budgets=C.BUDGETS, melde=None) -> dict:
    """{str(budget): gewählte Einstellung, Abstimm-Kennzahlen, Messungen je Zufalls-Seed, Einzelwerte Seed 1000 und die Kennzahlen (Seed 1000)
    der Einstellung, die nach q90 statt nach dem Median gewählt worden wäre}."""
    configs, ergebnisse = abstimmen(lage_key, verfahren, budgets, melde)
    wahl = {b: waehlen(ergebnisse, b, "median") for b in budgets}
    wahl_q90 = {b: waehlen(ergebnisse, b, "q90") for b in budgets}
    mess = [messen_je_wahl(lage_key, verfahren, configs, wahl, seed) for seed in C.SEEDS_MESSEN]
    if melde:
        melde(f"{lage_key} {verfahren} gemessen")
    anders = {b: j for b, j in wahl_q90.items() if j != wahl[b]}
    mess_q90 = messen_je_wahl(lage_key, verfahren, configs, anders, C.SEED_ANZEIGE) if anders else {}
    out = {}
    for b in budgets:
        i, ba = wahl[b], abstimm_budget(ergebnisse, b)
        out[str(b)] = dict(
            cfg=configs[i], abstimm=ergebnisse[i][ba], abstimm_budget=ba, mess=[kz(m[b]) for m in mess],
            werte=[round(float(x), 5) if np.isfinite(x) else None for x in mess[0][b]],
            cfg_q90=configs[wahl_q90[b]], mess_q90=kz(mess_q90[b]) if b in anders else kz(mess[0][b]),
        )
    return out
