"""Simulierte mittlere Kosten vieler Regeln u = -K x mit derselben Störung (eine Stellgröße), mit Stellgrenze und/oder Sättigung.

Für Lagen ohne Formel (Stellgrenze, Sättigung) wird jede Regel so bewertet wie ihr Vergleichswert: dieselben Würfe (Zufalls-Seed 9001), dieselbe
Zahl Läufe und Schritte. Die Rechnung läuft in Blöcken von Regeln nebeneinander; ohne Sättigung gibt sie dieselben Zahlen wie
`sav_welt.kosten_simuliert` (in den Tests geprüft). Gerechnet wird nur elementweise."""

from functools import lru_cache

import numpy as np

import sav_rng as rng
import sav_welt as w


def wirkung(u, c):
    """Wirksame Stellgröße: u / wurzel(1 + (u/c)^2); `c=None` heißt ohne Sättigung."""
    u = np.asarray(u, dtype=np.float64)
    return u if c is None else u / np.sqrt(1.0 + (u / c) ** 2)


@lru_cache(maxsize=4)
def _wuerfe(seed: int, laeufe: int, T: int) -> np.ndarray:
    """Störungen (T, laeufe) der Simulation; dieselben Werte wie Schritt für Schritt in `sav_welt.schritt` bei einer Stellgröße."""
    lauf = np.arange(laeufe)
    z = np.arange(T, dtype=np.uint64)[:, None]
    return rng.normal(seed, rng.STROM_STOERUNG, lauf[None, :], z)


def _block(strecke: w.Strecke, K: np.ndarray, c, start: np.ndarray, wuerfe: np.ndarray, einlauf: int) -> np.ndarray:
    """Kostensumme (Regeln, Läufe) nach dem Einlauf für die Gewichte K (Regeln, n), wie `sav_welt.uebergang`, ohne die Nulleinträge."""
    n, s, r, um = strecke.n, strecke.s, strecke.R[0, 0], strecke.u_max
    q = [(i, j, strecke.Q[i, j]) for i in range(n) for j in range(n) if strecke.Q[i, j] != 0]
    a = [[(j, strecke.A[i, j]) for j in range(n) if strecke.A[i, j] != 0] for i in range(n)]
    b = [strecke.B[i, 0] for i in range(n)]
    R, L = len(K), len(start)
    k = [K[:, i:i + 1] for i in range(n)]
    x = [np.broadcast_to(start[:, i], (R, L)) for i in range(n)]
    summe = np.zeros((R, L))
    for t in range(len(wuerfe)):
        u = -(k[0] * x[0])
        for i in range(1, n):
            u -= k[i] * x[i]
        if um is not None:
            np.clip(u, -um, um, out=u)
        wirk = u if c is None else wirkung(u, c)
        if t >= einlauf:
            kosten = 0.0
            for i, j, wert in q:
                kosten = kosten + wert * x[i] * x[j]
            kosten = kosten + r * wirk * wirk
            if c is not None:                               # gezählt wird die befohlene Stellgröße
                kosten = kosten + r * (u * u - wirk * wirk)
            summe += kosten
        v_ = wirk + s * wuerfe[t]
        neu = []
        for i in range(n):
            z = None
            for j, wert in a[i]:
                z = x[j] * wert if z is None else z + wert * x[j]
            if b[i] != 0:
                z = b[i] * v_ if z is None else z + b[i] * v_
            neu.append(np.zeros((R, L)) if z is None else z)
        x = neu
    return summe


def kosten_viele(strecke: w.Strecke, Ks, c=None, seed: int = 9001, laeufe: int = 4000, T: int = 600, einlauf: int = 100,
                 block: int | None = None) -> np.ndarray:
    """Mittlere Kosten je Schritt nach dem Einlauf für jede Regel in `Ks` (Regeln, 1, n). Nicht endliche Regeln oder Kosten: inf."""
    assert strecke.m == 1
    Ks = np.asarray(Ks, dtype=np.float64)
    block = block or max(1, 40_000 // laeufe)
    wuerfe = _wuerfe(seed, laeufe, T)
    start = w.start(strecke, seed, np.arange(laeufe), 0)
    werte = np.full(len(Ks), np.inf)
    gut = np.flatnonzero(np.all(np.isfinite(Ks.reshape(len(Ks), -1)), axis=1))
    with np.errstate(over="ignore", invalid="ignore"):
        for anfang in range(0, len(gut), block):
            teil = gut[anfang:anfang + block]
            summe = _block(strecke, Ks[teil, 0], c, start, wuerfe, einlauf)
            wert = np.mean(summe / (T - einlauf), axis=1)
            werte[teil] = np.where(np.isfinite(wert), wert, np.inf)
    return werte


def beste_lineare(strecke: w.Strecke, c, mitte, breite: float = 0.8, runden: int = 3, punkte: int = 9, laeufe: int = 500, T: int = 300,
                  seed: int = 9001) -> np.ndarray:
    """Beste gefundene lineare Regel (1, n) durch eine Gittersuche über die n Gewichte, in `runden` um die beste Stelle verfeinert."""
    mitte = np.array(mitte, dtype=np.float64).reshape(-1)
    best = (np.inf, mitte)
    for _ in range(runden):
        achsen = [np.linspace(c_ - breite * max(abs(c_), 0.3), c_ + breite * max(abs(c_), 0.3), punkte) for c_ in mitte]
        kandidaten = np.stack(np.meshgrid(*achsen, indexing="ij"), axis=-1).reshape(-1, len(mitte))
        werte = kosten_viele(strecke, kandidaten[:, None, :], c, seed=seed, laeufe=laeufe, T=T)
        i = int(np.argmin(werte))
        if werte[i] < best[0]:
            best = (float(werte[i]), kandidaten[i].copy())
        mitte, breite = best[1], breite / 3
    return best[1][None, :]
