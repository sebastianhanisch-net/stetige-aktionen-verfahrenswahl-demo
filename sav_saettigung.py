"""Sättigender Antrieb: die Stellgröße u wirkt nur als u / wurzel(1 + (u/c)^2), gezählt wird die befohlene u.

Die vier Lernverfahren werden nicht noch einmal geschrieben: `verfahren(c)` lädt eine zweite Kopie von `sav_verfahren`, deren Welt nur den
Übergang austauscht. Mit `c=None` (keine Sättigung) liefert sie dieselben Zahlen wie das Original (in den Tests geprüft)."""

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import sav_rng as rng
import sav_sim as sim
import sav_verfahren as v
import sav_welt as w


def uebergang(strecke: w.Strecke, x, u, stoerung, c):
    """Wie `sav_welt.uebergang`, nur wirkt `wirkung(u, c)` statt u; die Kosten zählen die befohlene Stellgröße."""
    u = w.klemme(strecke, u)
    wirksam = sim.wirkung(u, c)
    neu, kosten = w.uebergang(strecke, x, wirksam, stoerung)
    if c is not None:
        for i in range(strecke.m):
            for j in range(strecke.m):
                kosten = kosten + strecke.R[i, j] * (u[:, i] * u[:, j] - wirksam[:, i] * wirksam[:, j])
    return neu, kosten


def _welt(c) -> SimpleNamespace:
    def schritt(strecke, x, u, seed, lauf, t):
        z = np.uint64(t) * np.uint64(strecke.m)
        stoerung = np.stack([rng.normal(seed, rng.STROM_STOERUNG, lauf, z + np.uint64(j)) for j in range(strecke.m)], axis=1)
        return uebergang(strecke, x, u, stoerung, c)

    def episode(strecke, K, sigma, T, seed, lauf, nr):
        lauf = np.asarray(lauf)
        L, m = len(lauf), strecke.m
        X = np.zeros((L, T + 1, strecke.n))
        U = np.zeros((L, T, m))
        C = np.zeros((L, T))
        X[:, 0] = w.start(strecke, seed, lauf, nr)
        sig = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (L,))
        z = (np.arange(nr * T, (nr + 1) * T, dtype=np.uint64)[:, None] * np.uint64(m) + np.arange(m, dtype=np.uint64)[None, :])[None]
        E = rng.normal(seed, rng.STROM_POLITIK, lauf[:, None, None], z)
        W = rng.normal(seed, rng.STROM_STOERUNG, lauf[:, None, None], z)
        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(T):
                mittel = w.linear(K, X[:, t])
                for j in range(m):
                    U[:, t, j] = mittel[:, j] + sig * E[:, t, j]
                X[:, t + 1], C[:, t] = uebergang(strecke, X[:, t], U[:, t], W[:, t], c)
        return X, U, E, C

    return SimpleNamespace(Strecke=w.Strecke, start=w.start, linear=lambda K, x: w.linear(K, x), klemme=w.klemme, riccati=w.riccati,
                           kosten=w.kosten, kosten_optimal=w.kosten_optimal, schritt=schritt, episode=episode)


@lru_cache(maxsize=4)
def verfahren(c):
    """Das Verfahrensmodul für die Strecke mit Sättigung c; bei c=None das unveränderte `sav_verfahren`."""
    if c is None:
        return v
    spec = importlib.util.spec_from_file_location("sav_verfahren_saettigung", Path(v.__file__))
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    modul.w = _welt(c)
    return modul
