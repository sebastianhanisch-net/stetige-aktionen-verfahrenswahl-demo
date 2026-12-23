"""Die sieben Lagen: Strecke, Startregel, Vergleichswert. Dazu das Lernen (vier Verfahren) und die Bewertung (J/J*) je Lage.

Ohne Stellgrenze und Sättigung ist J/J* exakt (Lyapunow-Gleichung). Mit Stellgrenze oder Sättigung gibt es keine Formel: dann werden die
Kosten der gelernten Regel simuliert, mit denselben Würfen wie der Vergleichswert. Ein Lauf zählt als **weggelaufen** (J/J* = unendlich), wenn
die Regel nicht schätzbar ist; ohne Stellgrenze und Sättigung außerdem, wenn sie instabil ist (große endliche J/J* bleiben dort stehen); mit
Stellgrenze oder Sättigung dagegen, wenn sie simuliert mehr als das `WEG_AB`-Fache des Vergleichswerts kostet (oder ein Gewicht ab 1e6 hat)."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import sav_constants as C
import sav_gekappt
import sav_saettigung
import sav_sim
import sav_verfahren as v
import sav_welt as w


@dataclass(frozen=True)
class Lage:
    key: str
    strecke: w.Strecke
    K0: np.ndarray              # Startregel (m, n)
    c: float | None             # Sättigung
    jstern: float | None        # simulierter Vergleichswert; None: J/J* exakt aus der Formel

    @property
    def simuliert(self) -> bool:
        return self.jstern is not None


def wagen_kette(k: int, s: float = C.STRECKE_S) -> w.Strecke:
    """k getrennte Wagen als eine Strecke mit 2k Zuständen und k Stellgrößen (2k² Gewichte)."""
    a = np.array([[1.0, 1.0], [0.0, 1.0]])
    b = np.array([[0.0], [1.0]])
    return w.Strecke(f"wagen{k}", np.kron(np.eye(k), a), np.kron(np.eye(k), b), np.eye(2 * k), np.eye(k), s, None, 1.0)


@lru_cache(maxsize=None)
def lage(key: str) -> Lage:
    k = C.LAGE_WAGEN[key]
    s = C.STOERUNG_GROSS if key == "stoerung" else C.STRECKE_S
    strecke = wagen_kette(k, s)
    K_opt = w.riccati(strecke)[1]
    c, jstern = None, None
    K0 = C.STARTFAKTOR * K_opt
    if key == "start0":
        K0 = np.zeros_like(K_opt)
    elif key == "grenze":
        strecke = w.wagen(u_max=C.GRENZE_UMAX)
        jstern = C.J_STERN_GRENZE
    elif key == "saett":
        c, jstern = C.SAETTIGUNG_C, C.J_STERN_SAETT
    return Lage(key, strecke, K0, c, jstern)


def verfahren_liste(key: str) -> tuple:
    """Die verglichenen Zeilen einer Lage: unter der Stellgrenze zusätzlich die gekappte Fassung des Kritikers."""
    return C.VERFAHREN + (("kritiker_gekappt",) if key == "grenze" else ())


def lernen(lg: Lage, verfahren: str, budgets, laeufe, seed: int, cfg: dict) -> dict:
    """{budget: K (L, m, n)} eines Verfahrens in der Lage `lg`."""
    laeufe = np.asarray(laeufe)
    if verfahren == "kritiker_gekappt":
        return sav_gekappt.kritiker_gekappt(lg.strecke, lg.K0, budgets, laeufe, seed, **cfg)
    modul = sav_saettigung.verfahren(lg.c)
    fn = {"reinforce": modul.reinforce, "kritiker": modul.kritiker_regel, "modell": modul.modell_lqr, "suche": modul.suche}[verfahren]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return fn(lg.strecke, lg.K0, budgets, laeufe, seed, **cfg)


def bewerten(lg: Lage, K: np.ndarray, sim: dict | None = None) -> np.ndarray:
    """J/J* je Lauf für die Regeln K (L, m, n); inf = weggelaufen oder nicht schätzbar."""
    K = np.asarray(K, dtype=np.float64)
    if not lg.simuliert:
        return v.kosten_verhaeltnis(lg.strecke, K)
    flach = K.reshape(len(K), -1)
    brauchbar = np.all(np.isfinite(flach), axis=1) & (np.abs(np.nan_to_num(flach, nan=0.0, posinf=0.0, neginf=0.0)).max(axis=1) < 1e6)
    werte = np.full(len(K), np.inf)
    if brauchbar.any():
        eigene, wo = np.unique(flach[brauchbar], axis=0, return_inverse=True)       # gleiche Regeln nur einmal simulieren
        kosten = sav_sim.kosten_viele(lg.strecke, eigene.reshape((len(eigene),) + K.shape[1:]), lg.c, **(sim or C.MESS_SIM))
        werte[brauchbar] = kosten[np.asarray(wo).reshape(-1)] / lg.jstern
    return np.where(werte > C.WEG_AB, np.inf, werte)
