"""Gemeinsamer Messkern der Linie „Stetige Aktionen“: Strecken, exakte Orakel, Simulation.

Strecke: x' = A x + B (u + w), w ~ N(0, s² I), Kosten je Schritt x' Q x + u' R u. Die Störung greift wie die Stellgröße an.
Maß für eine gelernte Regel u = -K x (ohne Würfeln): **mittlere Kosten je Schritt im eingeschwungenen Zustand**, exakt J(K) = Spur((Q + K'RK) Σ)
mit Σ = M Σ M' + s² B B', M = A - BK. J(K) ist unendlich, wenn ein Eigenwert von M Betrag >= 1 hat. Die beste Regel K* löst die Riccati-Gleichung
(ohne Diskont); J* = s² Spur(B' P B).

Mit Stellgrenze |u_i| <= u_max gibt es keine Formel: `dp_grenze` rechnet eine relative Wertiteration auf einem Gitter (nur ein- und
zweidimensionale Zustände mit einer Stellgröße), `kosten_simuliert` misst eine Regel in vielen Läufen.

Die Simulation rechnet nur elementweise (keine Matrixprodukte über BLAS), damit die Läufe auf jeder Plattform bitgleich sind."""

from dataclasses import dataclass

import numpy as np

import sav_rng as rng


@dataclass(frozen=True)
class Strecke:
    name: str
    A: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    s: float                  # Streuung der Störung
    u_max: float | None = None
    s_start: float = 1.0      # Streuung der Startzustände

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.B.shape[1]


def _m(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def skalar(a: float = 1.0, s: float = 0.5, r: float = 1.0, u_max: float | None = None) -> Strecke:
    """Eine Abweichung vom Ziel, eine Korrektur: x' = a x + u + w. Mit a = 1, q = r = 1 ist P der Goldene Schnitt und K* = 0,618."""
    return Strecke("skalar", _m([[a]]), _m([[1.0]]), _m([[1.0]]), _m([[r]]), s, u_max, 1.0)


def wagen(s: float = 0.2, r: float = 1.0, u_max: float | None = None) -> Strecke:
    """Doppelintegrator der Regelungs-Linie: Ort und Geschwindigkeit, Stellgröße Beschleunigung, Takt 1."""
    return Strecke("wagen", _m([[1.0, 1.0], [0.0, 1.0]]), _m([[0.0], [1.0]]), _m(np.eye(2)), _m([[r]]), s, u_max, 1.0)


def doppelwagen(s: float = 0.2, r: float = 1.0, u_max: float | None = None) -> Strecke:
    """Zwei unabhängige Wagen (Ebene): vier Zustände, zwei Stellgrößen. Für den Vergleich „eine oder zwei Stellgrößen“."""
    a = _m([[1.0, 1.0], [0.0, 1.0]])
    A = _m(np.block([[a, np.zeros((2, 2))], [np.zeros((2, 2)), a]]))
    B = _m([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    return Strecke("doppelwagen", A, B, _m(np.eye(4)), _m(r * np.eye(2)), s, u_max, 1.0)


# ------------------------------------------------------------------ exakte Orakel (ohne Stellgrenze)

def riccati(strecke: Strecke, schritte: int = 10_000, tol: float = 1e-13) -> tuple[np.ndarray, np.ndarray]:
    """(P, K*) durch Rückwärtsrechnung bis zum Fixpunkt."""
    A, B, Q, R = strecke.A, strecke.B, strecke.Q, strecke.R
    P = Q.copy()
    for _ in range(schritte):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        neu = Q + A.T @ P @ (A - B @ K)
        neu = (neu + neu.T) / 2.0
        fertig = np.max(np.abs(neu - P)) < tol * max(1.0, np.max(np.abs(neu)))
        P = neu
        if fertig:
            return P, np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    raise RuntimeError("Riccati konvergiert nicht")


def spektralradius(strecke: Strecke, K) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(strecke.A - strecke.B @ _m(K)))))


def _lyapunov(M: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Σ = M Σ M' + W."""
    n = M.shape[0]
    S = np.linalg.solve(np.eye(n * n) - np.kron(M, M), W.reshape(-1)).reshape(n, n)
    return (S + S.T) / 2.0


def sigma_stationaer(strecke: Strecke, K, sigma: float = 0.0) -> np.ndarray:
    M = strecke.A - strecke.B @ _m(K)
    return _lyapunov(M, (strecke.s ** 2 + sigma ** 2) * (strecke.B @ strecke.B.T))


def kosten(strecke: Strecke, K, sigma: float = 0.0) -> float:
    """Mittlere Kosten je Schritt der Regel u = -Kx + sigma*eps; inf, wenn die Regelung instabil ist."""
    K = _m(K)
    if spektralradius(strecke, K) >= 1.0 - 1e-9:
        return float("inf")
    S = sigma_stationaer(strecke, K, sigma)
    return float(np.trace((strecke.Q + K.T @ strecke.R @ K) @ S) + sigma ** 2 * np.trace(strecke.R))


def kosten_optimal(strecke: Strecke) -> float:
    P, _ = riccati(strecke)
    return float(strecke.s ** 2 * np.trace(strecke.B.T @ P @ strecke.B))


def p_von(strecke: Strecke, K) -> np.ndarray:
    """Wertmatrix der Regel: P = Q + K'RK + M'PM."""
    K = _m(K)
    M = strecke.A - strecke.B @ K
    return _lyapunov(M.T, strecke.Q + K.T @ strecke.R @ K)


def gradient(strecke: Strecke, K, sigma: float = 0.0) -> np.ndarray:
    """Exakter Gradient von `kosten` nach K (nur für stabile K): 2 ((R + B'PB) K - B'PA) Σ."""
    K = _m(K)
    return natuerlicher_gradient(strecke, K) @ sigma_stationaer(strecke, K, sigma)


def natuerlicher_gradient(strecke: Strecke, K) -> np.ndarray:
    """Gradient mal Σ^-1: 2 ((R + B'PB) K - B'PA)."""
    K = _m(K)
    A, B, R = strecke.A, strecke.B, strecke.R
    P = p_von(strecke, K)
    return 2.0 * ((R + B.T @ P @ B) @ K - B.T @ P @ A)


# ------------------------------------------------------------------ Simulation (vektorisiert, elementweise)

def start(strecke: Strecke, seed: int, lauf: np.ndarray, episode: int) -> np.ndarray:
    """Startzustände (len(lauf), n)."""
    z = np.uint64(episode) * np.uint64(strecke.n)
    return np.stack([strecke.s_start * rng.normal(seed, rng.STROM_START, lauf, z + np.uint64(i)) for i in range(strecke.n)], axis=1)


def klemme(strecke: Strecke, u: np.ndarray) -> np.ndarray:
    return u if strecke.u_max is None else np.clip(u, -strecke.u_max, strecke.u_max)


def schritt(strecke: Strecke, x: np.ndarray, u: np.ndarray, seed: int, lauf: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    """x (L, n), u (L, m), globaler Schrittzähler t. Rückgabe: (x', Kosten je Lauf). u wird an der Stellgrenze geklemmt; die Kosten zählen
    die geklemmte Stellgröße."""
    z = np.uint64(t) * np.uint64(strecke.m)
    stoerung = np.stack([rng.normal(seed, rng.STROM_STOERUNG, lauf, z + np.uint64(j)) for j in range(strecke.m)], axis=1)
    return uebergang(strecke, x, u, stoerung)


def uebergang(strecke: Strecke, x: np.ndarray, u: np.ndarray, stoerung: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wie `schritt`, mit schon gezogener Störung (L, m) in Einheiten der Standardnormalverteilung."""
    u = klemme(strecke, u)
    L = x.shape[0]
    c = np.zeros(L)
    for i in range(strecke.n):
        for j in range(strecke.n):
            c = c + strecke.Q[i, j] * x[:, i] * x[:, j]
    for i in range(strecke.m):
        for j in range(strecke.m):
            c = c + strecke.R[i, j] * u[:, i] * u[:, j]
    v = [u[:, j] + strecke.s * stoerung[:, j] for j in range(strecke.m)]
    neu = np.zeros_like(x)
    for i in range(strecke.n):
        summe = np.zeros(L)
        for k in range(strecke.n):
            summe = summe + strecke.A[i, k] * x[:, k]
        for j in range(strecke.m):
            summe = summe + strecke.B[i, j] * v[j]
        neu[:, i] = summe
    return neu, c


def linear(K: np.ndarray, x: np.ndarray) -> np.ndarray:
    """u = -K x; K (m, n) für alle Läufe gleich oder (L, m, n) je Lauf."""
    K = _m(K)
    if K.ndim == 2:
        K = np.broadcast_to(K, (x.shape[0],) + K.shape)
    u = np.zeros((x.shape[0], K.shape[1]))
    for j in range(K.shape[1]):
        for i in range(x.shape[1]):
            u[:, j] = u[:, j] - K[:, j, i] * x[:, i]
    return u


def episode(strecke: Strecke, K, sigma, T: int, seed: int, lauf: np.ndarray, nr: int):
    """Eine Episode je Lauf mit u = -Kx + sigma*eps. Rückgabe: X (L, T+1, n), U (L, T, m) ungeklemmt, eps (L, T, m), C (L, T).
    `sigma` ist eine Zahl oder ein Vektor je Lauf. Schrittzähler: nr*T + t; bei festem T sind die Würfe je Episode eindeutig."""
    lauf = np.asarray(lauf)
    L, m = len(lauf), strecke.m
    X = np.zeros((L, T + 1, strecke.n))
    U = np.zeros((L, T, m))
    C = np.zeros((L, T))
    X[:, 0] = start(strecke, seed, lauf, nr)
    sig = np.broadcast_to(_m(sigma), (L,))
    # alle Würfel der Episode in einem Zug (zählerbasiert, daher wertgleich zum Ziehen Schritt für Schritt)
    z = (np.arange(nr * T, (nr + 1) * T, dtype=np.uint64)[:, None] * np.uint64(m) + np.arange(m, dtype=np.uint64)[None, :])[None]
    E = rng.normal(seed, rng.STROM_POLITIK, lauf[:, None, None], z)
    W = rng.normal(seed, rng.STROM_STOERUNG, lauf[:, None, None], z)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(T):
            mittel = linear(K, X[:, t])
            for j in range(m):
                U[:, t, j] = mittel[:, j] + sig * E[:, t, j]
            X[:, t + 1], C[:, t] = uebergang(strecke, X[:, t], U[:, t], W[:, t])
    return X, U, E, C


def kosten_simuliert(strecke: Strecke, regel, seed: int = 9001, laeufe: int = 2000, T: int = 400, einlauf: int = 100) -> float:
    """Mittlere Kosten je Schritt nach dem Einlauf. `regel(x) -> u` (L, m); gleiche Würfe für jede Regel (gemeinsame Zufallszahlen)."""
    lauf = np.arange(laeufe)
    x = start(strecke, seed, lauf, 0)
    summe = np.zeros(laeufe)
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(T):
            x, c = schritt(strecke, x, regel(x), seed, lauf, t)
            if t >= einlauf:
                summe = summe + c
    return float(np.mean(summe / (T - einlauf)))


# ------------------------------------------------------------------ Orakel mit Stellgrenze (Gitter)

def vergleichswert_grenze(strecke: Strecke, punkte=(241, 161), n_u: int = 41) -> float:
    """Der eine Vergleichswert J* aller Stücke mit Stellgrenze: simulierte Kosten der Gitterregel (skalar oder Wagen), feste Einstellung."""
    punkte = punkte[:strecke.n] if strecke.n == len(punkte) else (961,)
    halb = (8.0,) if strecke.n == 1 else (6.0, 4.0)
    loes = dp_grenze(strecke, halb=halb, punkte=punkte, n_u=n_u if strecke.n == 2 else 201)
    return kosten_simuliert(strecke, lambda x: _interpoliere(loes.achsen, loes.u, [x[:, i] for i in range(strecke.n)])[:, None],
                            seed=9001, laeufe=4000, T=600, einlauf=100)


# Gauß-Hermite, 7 Knoten für die Standardnormalverteilung
_GH_X = (-3.7504397177257423, -2.3667594107345415, -1.1544053947399682, 0.0, 1.1544053947399682, 2.3667594107345415, 3.7504397177257423)
_GH_W = (0.000548268855972218, 0.030757123967586, 0.240123178605013, 0.457142857142857, 0.240123178605013, 0.030757123967586, 0.000548268855972218)


@dataclass
class Gitterloesung:
    achsen: list            # je Zustandsdimension die Gitterpunkte
    kosten: float           # mittlere Kosten je Schritt
    h: np.ndarray           # relative Werte
    u: np.ndarray           # beste (bzw. ausgewertete) Stellgröße je Gitterpunkt
    schritte: int


def _interpoliere(achsen, werte, punkte):
    """Lineare bzw. bilineare Interpolation; Punkte außerhalb werden an den Rand geklemmt."""
    idx, anteil = [], []
    for d, a in enumerate(achsen):
        p = (np.clip(punkte[d], a[0], a[-1]) - a[0]) / (a[1] - a[0])
        i = np.minimum(p.astype(np.int64), len(a) - 2)
        idx.append(i)
        anteil.append(p - i)
    if len(achsen) == 1:
        i, f = idx[0], anteil[0]
        return werte[i] * (1 - f) + werte[i + 1] * f
    (i, j), (f, g) = idx, anteil
    return (werte[i, j] * (1 - f) * (1 - g) + werte[i + 1, j] * f * (1 - g)
            + werte[i, j + 1] * (1 - f) * g + werte[i + 1, j + 1] * f * g)


def dp_grenze(strecke: Strecke, halb=(6.0, 4.0), punkte=(121, 81), n_u: int = 41, regel=None, tol: float = 1e-6,
              max_schritte: int = 3000) -> Gitterloesung:
    """Relative Wertiteration für die mittleren Kosten. Ohne `regel` die beste Stellgröße aus `n_u` Stufen in [-u_max, u_max]; mit
    `regel(x) -> u` (L, 1) die Bewertung dieser Regel auf demselben Gitter.

    **Nicht als Vergleichswert J* benutzen** (2026-12-22 nachgemessen, Wagen, u_max 0,5): der Rechenwert liegt bei (121, 81) Punkten 4,5 %
    und bei (241, 161) noch 1,3 % über den simulierten Kosten der eigenen Gitterregel (lineare Interpolation). Vergleichswert ist die
    **simulierte Gitterregel** (`loesung.u` interpolieren, dann `kosten_simuliert`). Für gestufte Regeln (Sprünge) sind 7 Knoten zu wenig."""
    assert strecke.m == 1 and strecke.n in (1, 2) and (strecke.u_max is not None or regel is not None)
    n = strecke.n
    achsen = [np.linspace(-halb[d], halb[d], punkte[d]) for d in range(n)]
    netz = np.meshgrid(*achsen, indexing="ij")
    form = netz[0].shape
    flach = np.stack([g.reshape(-1) for g in netz], axis=1)
    if regel is None:
        stufen = np.linspace(-strecke.u_max, strecke.u_max, n_u)
        aktionen = [np.full(len(flach), v) for v in stufen]
    else:
        aktionen = [klemme(strecke, regel(flach))[:, 0]]
    kosten_je, ziele = [], []
    for u in aktionen:
        c = strecke.R[0, 0] * u * u
        for i in range(n):
            for j in range(n):
                c = c + strecke.Q[i, j] * flach[:, i] * flach[:, j]
        kosten_je.append(c.reshape(form))
        je_knoten = []
        for z in _GH_X:
            v = u + strecke.s * z
            ziel = []
            for i in range(n):
                summe = strecke.B[i, 0] * v
                for k in range(n):
                    summe = summe + strecke.A[i, k] * flach[:, k]
                ziel.append(summe.reshape(form))
            je_knoten.append(ziel)
        ziele.append(je_knoten)
    h = np.zeros(form)
    mitte = tuple(p // 2 for p in punkte[:n])
    rho = 0.0
    for schritt_nr in range(1, max_schritte + 1):
        beste = np.full(form, np.inf)
        wahl = np.zeros(form, dtype=np.int64)
        for a in range(len(aktionen)):
            erwartet = kosten_je[a].copy()
            for gewicht, ziel in zip(_GH_W, ziele[a]):
                erwartet = erwartet + gewicht * _interpoliere(achsen, h, ziel)
            besser = erwartet < beste
            beste = np.where(besser, erwartet, beste)
            wahl = np.where(besser, a, wahl)
        rho_neu = float(beste[mitte])
        neu = beste - rho_neu
        aenderung = float(np.max(np.abs(neu - h)))
        h = neu
        fertig = abs(rho_neu - rho) < tol and aenderung < 100 * tol
        rho = rho_neu
        if fertig:
            break
    u = np.stack([a.reshape(form) for a in aktionen])
    u_best = np.take_along_axis(u, wahl[None], axis=0)[0]
    return Gitterloesung(achsen, rho, h, u_best, schritt_nr)
