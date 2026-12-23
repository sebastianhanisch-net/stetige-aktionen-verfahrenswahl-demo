"""Wachsendes Beispiel: ein Lauf je Verfahren mit den Einstellungen der Messung, live gerechnet; dazu die Fahrt unter den gelernten Regeln."""

from dataclasses import dataclass

import numpy as np

import sav_constants as C
import sav_daten
import sav_lagen as L
import sav_rng as rng
import sav_saettigung
import sav_schnell
import sav_welt as w


@dataclass(frozen=True)
class Gelernt:
    verfahren: str
    cfg: dict
    K: np.ndarray               # (m, n)
    ratio: float                # J/J*, inf = weggelaufen


def cfg_fuer(lage: str, verfahren: str, budget: int) -> dict:
    """Die auf dem Abstimm-Seed gewählte Einstellung für diese Lage, dieses Verfahren und diese Schrittzahl."""
    return dict(sav_daten.eintrag(lage, verfahren, budget)["cfg"])


def lauf(lage: str, verfahren: str, budget: int, seed: int) -> Gelernt:
    """Ein Lauf (Laufnummer 0) mit Zufalls-Seed `seed`."""
    lg = L.lage(lage)
    cfg = cfg_fuer(lage, verfahren, budget)
    with sav_schnell.beschleunigt():
        K = L.lernen(lg, verfahren, [budget], [0], seed, cfg)[budget]
    return Gelernt(verfahren, cfg, K[0], float(L.bewerten(lg, K)[0]))


def fahrt(lage: str, K, seed: int, schritte: int = C.LIVE_SCHRITTE) -> np.ndarray:
    """Zustände (schritte + 1, n) ohne Politik-Rauschen, Anfang und Störungen aus `seed` (für alle Regeln gleich). Endet früh, wenn |x| > 1e6."""
    lg = L.lage(lage)
    st = lg.strecke
    lauf0 = np.array([0])
    x = w.start(st, seed, lauf0, 0)
    xs = [x[0].copy()]
    K = np.asarray(K, dtype=np.float64)[None, ...]
    for t in range(schritte):
        u = w.linear(K, x)
        if lg.c is None:
            x, _ = w.schritt(st, x, u, seed, lauf0, t)
        else:
            z = np.uint64(t) * np.uint64(st.m)
            stoerung = np.stack([rng.normal(seed, rng.STROM_STOERUNG, lauf0, z + np.uint64(j)) for j in range(st.m)], axis=1)
            x, _ = sav_saettigung.uebergang(st, x, u, stoerung, lg.c)
        xs.append(x[0].copy())
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e6:
            break
    return np.array(xs)


def _mal(n: int) -> str:
    return "1 Verbesserung" if n == 1 else f"{n} Verbesserungen"


def budgetrechnung(budget: int, verfahren: str, cfg: dict) -> str:
    """Wie ein Verfahren die Schritte verbraucht, als Satz für die Tabelle."""
    T = cfg.get("T", cfg.get("t_ep", 50))
    if verfahren == "reinforce":
        return f"{cfg['E']} Episoden zu je {T} Schritten je Verbesserung: {_mal(budget // (cfg['E'] * T))}"
    if verfahren == "suche":
        return f"{cfg['N']} Richtungen, je zwei Versuche zu {T} Schritten: {_mal(budget // (cfg['N'] * 2 * T))}"
    if verfahren in ("kritiker", "kritiker_gekappt"):
        return f"alle {cfg['jede']} Schritte eine neue Regel: {_mal(budget // cfg['jede'])}"
    return f"eine Schätzung aus {budget} Schritten ({T} je Versuch)"
