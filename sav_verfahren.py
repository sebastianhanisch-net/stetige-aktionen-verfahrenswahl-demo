"""Die Lernverfahren der Linie, je einmal und für alle Stücke gleich (Zahlen verschiedener Stücke bleiben so vergleichbar).

Gemeinsame Regeln
* Regel: u = -K x (+ sigma * eps), K (m, n).
* Jedes Verfahren läuft für viele unabhängige Läufe zugleich (`laeufe`: Nummern unter 65) und hängt je Lauf nur von (Zufalls-Seed,
  Laufnummer, Einstellung) ab, nicht davon, welche anderen Läufe mitrechnen.
* **Zähleinheit: Schritte in der Umgebung je Lauf.** `budgets` ist eine Liste davon; zurück kommt {budget: K (L, m, n)} mit dem Stand nach
  der letzten vollständig bezahlten Iteration. Unbrauchbare Ergebnisse (nicht schätzbar) sind nan.
* Bewertet wird die Regel ohne Würfeln mit `kosten_verhaeltnis` (J/J*, inf = instabil)."""

import numpy as np

import sav_rng as rng
import sav_welt as w

WELT = 1000          # Welt-Nummer = Lauf * WELT + Nummer der Episode innerhalb der Iteration
MAXLAUF = 65         # damit die Welt-Nummer in die 16 Bit für den Lauf passt


def welt_ids(laeufe, je_lauf: int) -> np.ndarray:
    laeufe = np.asarray(laeufe)
    assert laeufe.max() < MAXLAUF and je_lauf <= WELT
    return (laeufe[:, None] * WELT + np.arange(je_lauf)[None, :]).reshape(-1)


def kosten_verhaeltnis(strecke: w.Strecke, K: np.ndarray) -> np.ndarray:
    """J(K)/J* je Lauf; K (L, m, n). inf bei instabiler oder nicht endlicher Regel."""
    jopt = w.kosten_optimal(strecke)
    return np.array([w.kosten(strecke, k) / jopt if np.all(np.isfinite(k)) and np.max(np.abs(k)) < 1e6 else np.inf for k in K])


def kennzahlen(v: np.ndarray) -> dict:
    """Median, 90-%-Quantil (nächsthöherer Wert) und Anteil instabiler Läufe; instabile zählen als inf, nie als große Zahl im Mittel."""
    v = np.asarray(v, dtype=np.float64)
    s = np.sort(np.where(np.isfinite(v), v, np.inf))
    return dict(median=float(np.median(s)), q90=float(s[min(len(s) - 1, int(np.ceil(0.9 * len(s))) - 1)]),
                instabil=float(np.mean(~np.isfinite(v))))


def _start_k(K0, L: int) -> np.ndarray:
    K0 = np.asarray(K0, dtype=np.float64)
    return np.broadcast_to(K0, (L,) + K0.shape).copy()


def _paare(d: int):
    return [(i, j) for i in range(d) for j in range(i, d)]


def _quad(z: np.ndarray) -> np.ndarray:
    return np.stack([z[..., i] * z[..., j] for i, j in _paare(z.shape[-1])], axis=-1)


# ------------------------------------------------------------------ REINFORCE mit Gauß-Politik

def reinforce(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, sigma: float, alpha: float, T: int = 20, E: int = 4,
              schritt: str = "norm", basis: str = "quad", dmax: float | None = None, geklemmt: bool = False,
              sigma_lernen: float = 0.0, tau: float = 0.0, verlauf: list | None = None):
    """Gauß-Politik, Restkosten innerhalb der Episode, E Episoden der Länge T je Schritt.

    schritt: 'fest' (alpha*g), 'norm' (alpha*g/|g|), 'natur' (alpha*sigma^2*g*Sigma_x^-1). `dmax` kappt die Länge eines Schritts
    ('fest', 'natur'). basis: 'ohne', 'zeit' (Mittel der Episoden je Zeitpunkt, braucht E >= 2), 'quad' (kleinste Quadrate in x_i x_j und
    Restdauer). geklemmt: die geklemmte statt der gewürfelten Aktion in die Score-Funktion (verzerrt; Gegenbeispiel). sigma_lernen > 0:
    auch log sigma wird gelernt, Schritt höchstens 0,1; tau ist der Entropiebonus. `verlauf` sammelt je Iteration (Schritte, sigma)."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    K = _start_k(K0, L)
    logsig = np.full(L, np.log(sigma))
    ids = welt_ids(laeufe, E)
    je = T * E
    aus, it = {}, 0
    rest = np.arange(T, 0, -1, dtype=np.float64)
    for budget in sorted(budgets):
        while (it + 1) * je <= budget:
            sig = np.exp(logsig)
            X, U, Eps, C = w.episode(strecke, np.repeat(K, E, axis=0), np.repeat(sig, E), T, seed, ids, it)
            X = np.nan_to_num(np.clip(X, -1e6, 1e6))[:, :T].reshape(L, E, T, n)
            C = np.nan_to_num(np.minimum(C, 1e12), nan=1e12).reshape(L, E, T)
            eps = Eps.reshape(L, E, T, m)
            if geklemmt:
                Uu = U.reshape(L, E, T, m)
                mittel = Uu - sig[:, None, None, None] * eps
                eps = (w.klemme(strecke, Uu) - mittel) / sig[:, None, None, None]
            G = np.cumsum(C[:, :, ::-1], axis=2)[:, :, ::-1]
            if basis == "zeit":
                A = G - G.mean(axis=1, keepdims=True)
            elif basis == "quad":
                anteil = np.broadcast_to(rest[None, None, :, None] / T, (L, E, T, 1))
                F = np.concatenate([np.ones((L, E, T, 1)), anteil, _quad(X), _quad(X) * anteil], axis=3).reshape(L, E * T, -1)
                sk = np.sqrt((F ** 2).mean(axis=1)) + 1e-12
                Fs = F / sk[:, None, :]
                M = Fs.transpose(0, 2, 1) @ Fs + 1e-6 * E * T * np.eye(F.shape[2])
                koef = np.linalg.solve(M, Fs.transpose(0, 2, 1) @ G.reshape(L, E * T, 1))
                A = G - (Fs @ koef).reshape(L, E, T)
            else:
                assert basis == "ohne"
                A = G
            g = np.nan_to_num(-np.einsum("letm,letn,let->lmn", eps, X, A) / sig[:, None, None] / (E * T))
            if sigma_lernen > 0:
                gs = np.einsum("letm,let->l", eps ** 2 - 1.0, A) / (E * T) - tau * m
                logsig = np.clip(logsig - np.clip(sigma_lernen * np.nan_to_num(gs), -0.1, 0.1), np.log(1e-3), np.log(1e2))
            if schritt == "norm":
                delta = -alpha * g / (np.sqrt((g ** 2).sum(axis=(1, 2)))[:, None, None] + 1e-12)
            else:
                if schritt == "natur":
                    S = np.einsum("letn,letk->lnk", X, X) / (E * T) + 1e-6 * np.eye(n)
                    g = np.linalg.solve(S, g.transpose(0, 2, 1)).transpose(0, 2, 1) * (sig ** 2)[:, None, None]
                else:
                    assert schritt == "fest"
                delta = -alpha * g
                if dmax is not None:
                    laenge = np.sqrt((delta ** 2).sum(axis=(1, 2)))
                    delta = delta * np.minimum(1.0, dmax / np.maximum(laenge, 1e-12))[:, None, None]
            K = np.clip(K + np.nan_to_num(delta), -20, 20)
            it += 1
            if verlauf is not None:
                verlauf.append((it * je, np.exp(logsig).copy()))
        aus[budget] = K.copy()
    return aus


# ------------------------------------------------------------------ Kritiker Q(x,u) quadratisch (LSTD) und deterministische Regel

def _t_matrix(K: np.ndarray) -> np.ndarray:
    """T mit phi(x, -Kx) = T psi(x); K (L, m, n)."""
    L, m, n = K.shape
    M = np.concatenate([np.broadcast_to(np.eye(n), (L, n, n)), -K], axis=1)
    zp, xp = _paare(n + m), _paare(n)
    T = np.zeros((L, len(zp), len(xp)))
    for r, (i, j) in enumerate(zp):
        for s, (a, b) in enumerate(xp):
            T[:, r, s] = M[:, i, a] * M[:, j, a] if a == b else M[:, i, a] * M[:, j, b] + M[:, i, b] * M[:, j, a]
    return T


class Kritiker:
    """Laufende Summen über alle Übergänge; daraus der Kritiker jeder Regel K, ohne den Speicher noch einmal zu durchlaufen."""

    def __init__(self, L: int, n: int, m: int):
        self.L, self.n, self.m = L, n, m
        p, q = len(_paare(n + m)), len(_paare(n))
        self.p = p
        self.M1, self.M2, self.M3 = np.zeros((L, p, p)), np.zeros((L, p, q)), np.zeros((L, q, q))
        self.m1, self.m2 = np.zeros((L, p)), np.zeros((L, q))
        self.b, self.d, self.b0 = np.zeros((L, p)), np.zeros((L, q)), np.zeros(L)
        self.S = np.zeros((L, n, n))
        self.N = 0

    def neu(self, X, U, C, Xn):
        """X (B, L, n), U (B, L, m) angelegt, C (B, L), Xn (B, L, n)."""
        phi, psi = _quad(np.concatenate([X, U], axis=2)), _quad(Xn)
        self.M1 += np.einsum("bli,blj->lij", phi, phi)
        self.M2 += np.einsum("bli,blj->lij", phi, psi)
        self.M3 += np.einsum("bli,blj->lij", psi, psi)
        self.m1 += phi.sum(0)
        self.m2 += psi.sum(0)
        self.b += np.einsum("bli,bl->li", phi, C)
        self.d += np.einsum("bli,bl->li", psi, C)
        self.b0 += C.sum(0)
        self.S += np.einsum("bli,blj->lij", X, X)
        self.N += X.shape[0]

    def h(self, K, art: str = "mittel", gamma: float = 1.0, ridge: float = 1e-9) -> np.ndarray:
        """H (L, n+m, n+m) mit Q(z) = z' H z + Konstante. art: 'mittel' (LSTD, mittlere Kosten), 'diskont' (LSTD mit gamma),
        'residuum' (Regression auf den Bellman-Fehler, bei Störung verzerrt; Gegenbeispiel)."""
        L, p = self.L, self.p
        T = _t_matrix(K)
        if art == "residuum":
            A = np.zeros((L, p + 1, p + 1))
            M2T = self.M2 @ T.transpose(0, 2, 1)
            A[:, :p, :p] = self.M1 - M2T - M2T.transpose(0, 2, 1) + T @ self.M3 @ T.transpose(0, 2, 1)
            kreuz = self.m1 - np.einsum("lpq,lq->lp", T, self.m2)
            A[:, :p, p] = A[:, p, :p] = kreuz
            A[:, p, p] = self.N
            r = np.zeros((L, p + 1))
            r[:, :p] = self.b - np.einsum("lpq,lq->lp", T, self.d)
            r[:, p] = self.b0
        else:
            assert art in ("mittel", "diskont")
            g = 1.0 if art == "mittel" else gamma
            A = np.zeros((L, p + 1, p + 1))
            A[:, :p, :p] = self.M1 - g * self.M2 @ T.transpose(0, 2, 1)
            A[:, p, :p] = self.m1 - g * np.einsum("lpq,lq->lp", T, self.m2)
            A[:, :p, p] = self.m1 if art == "mittel" else (1 - g) * self.m1
            A[:, p, p] = self.N if art == "mittel" else (1 - g) * self.N
            r = np.concatenate([self.b, self.b0[:, None]], axis=1)
        A = A + ridge * max(self.N, 1) * np.eye(p + 1)
        try:
            th = np.linalg.solve(A, r[..., None])[..., 0]
        except np.linalg.LinAlgError:
            th = np.stack([np.linalg.lstsq(A[k], r[k], rcond=None)[0] for k in range(L)])
        d = self.n + self.m
        H = np.zeros((L, d, d))
        for k, (i, j) in enumerate(_paare(d)):
            H[:, i, j] = H[:, j, i] = th[:, k] if i == j else th[:, k] / 2
        return H


def _verbessere(kr: Kritiker, K, regel, alpha, dmax, art, gamma):
    n = kr.n
    H = kr.h(K, art, gamma)
    Huu, Hux = H[:, n:, n:], H[:, n:, :n]
    ok = np.all(np.isfinite(H), axis=(1, 2))
    if regel == "gierig":
        ok = ok & (np.linalg.eigvalsh(np.where(ok[:, None, None], Huu, np.eye(kr.m))).min(axis=1) > 1e-9)
        neu = K.copy()
        if ok.any():
            neu[ok] = np.linalg.solve(Huu[ok], Hux[ok])
        delta = neu - K
    else:
        G = Huu @ K - Hux                                   # halbe Ableitung von Q nach u an der Stelle -Kx, je x
        if regel == "gradient":
            G = 2 * G @ (kr.S / kr.N)
        else:
            assert regel == "natur"
        delta = -alpha * np.where(ok[:, None, None], np.nan_to_num(G), 0.0)
    if dmax is not None:
        laenge = np.sqrt((delta ** 2).sum(axis=(1, 2)))
        delta = delta * np.minimum(1.0, dmax / np.maximum(laenge, 1e-12))[:, None, None]
    return K + np.nan_to_num(delta)


def kritiker_regel(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, sigma_e: float = 0.3, jede: int = 20, regel: str = "gierig",
                   alpha: float = 0.1, dmax: float | None = None, art: str = "mittel", gamma: float = 1.0, t_ep: int = 50,
                   nur_letzte: bool = False):
    """Deterministische Regel mit Erkundungsrauschen sigma_e; alle `jede` Schritte neuer Kritiker aus dem Speicher und eine Verbesserung.

    regel: 'gierig' (K = H_uu^-1 H_ux, Politikiteration = LSPI), 'gradient' (deterministischer Politikgradient), 'natur'.
    nur_letzte: Kritiker nur aus den letzten `jede` Schritten (ohne Speicher)."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    K = _start_k(K0, L)
    kr = Kritiker(L, n, m)
    X, U, C, Xn = np.zeros((jede, L, n)), np.zeros((jede, L, m)), np.zeros((jede, L)), np.zeros((jede, L, n))
    x = w.start(strecke, seed, laeufe, 0)
    aus, voll, t = {}, 0, 0
    with np.errstate(over="ignore", invalid="ignore"):
        for budget in sorted(budgets):
            while t < budget:
                if t > 0 and t % t_ep == 0:
                    x = w.start(strecke, seed, laeufe, t // t_ep)
                u = w.linear(K, x)
                for j in range(m):
                    u[:, j] += sigma_e * rng.normal(seed, rng.STROM_POLITIK, laeufe, t * m + j)
                xn, c = w.schritt(strecke, x, u, seed, laeufe, t)
                X[voll], U[voll], C[voll], Xn[voll] = x, w.klemme(strecke, u), c, xn
                voll += 1
                weg = ~np.all(np.abs(xn) < 1e3, axis=1)          # weggelaufene Läufe neu starten
                x = np.where(weg[:, None], w.start(strecke, seed, laeufe, 100_000 + t), xn) if weg.any() else xn
                t += 1
                if voll == jede:
                    if nur_letzte:
                        kr = Kritiker(L, n, m)
                    kr.neu(X, U, C, Xn)
                    voll = 0
                    K = _verbessere(kr, K, regel, alpha, dmax, art, gamma)
            aus[budget] = K.copy()
    return aus


# ------------------------------------------------------------------ Modell schätzen, dann LQR

def modell_lqr(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, sigma_e: float = 0.3, T: int = 50, befohlen: bool = False,
               modelle: dict | None = None):
    """Daten mit der Startregel K0 plus Erkundung sammeln (Episoden der Länge T), [A B] mit kleinsten Quadraten schätzen, Riccati lösen.

    befohlen: die gewürfelte statt der an der Stellgrenze angelegten Aktion in die Schätzung (Gegenbeispiel). Zu wenig Rang: nan.
    `modelle` sammelt je Budget die geschätzten (A, B)."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    noetig = max(budgets)
    K0L = _start_k(K0, L)
    Zs, Ys = [], []
    for ep in range((noetig + T - 1) // T):
        X, U, _, _ = w.episode(strecke, K0L, sigma_e, T, seed, laeufe, ep)
        u = U if befohlen else w.klemme(strecke, U)
        Zs.append(np.concatenate([X[:, :T], u], axis=2))
        Ys.append(X[:, 1:])
    Z, Y = np.concatenate(Zs, axis=1), np.concatenate(Ys, axis=1)
    aus = {}
    for budget in sorted(budgets):
        K = np.full((L, m, n), np.nan)
        Ad, Bd = np.full((L, n, n), np.nan), np.full((L, n, m), np.nan)
        for i in range(L):
            theta, _, rang, _ = np.linalg.lstsq(Z[i, :budget], Y[i, :budget], rcond=1e-9)
            if rang < n + m or not np.all(np.isfinite(theta)):
                continue
            Ad[i], Bd[i] = theta.T[:, :n], theta.T[:, n:]
            try:
                dach = w.Strecke("dach", Ad[i], Bd[i], strecke.Q, strecke.R, strecke.s)
                K[i] = w.riccati(dach, schritte=3000, tol=1e-11)[1]
            except (RuntimeError, np.linalg.LinAlgError):
                pass
        aus[budget] = K
        if modelle is not None:
            modelle[budget] = (Ad, Bd)
    return aus


# ------------------------------------------------------------------ Zufallssuche (ARS nach Mania u. a. 2018)

def suche(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, alpha: float, nu: float, N: int = 8, b: int = 4, T: int = 50,
          gleiche_stoerung: bool = False):
    """N zufällige Änderungen d der Gewichte, je eine Episode mit K+nu*d und K-nu*d; Schritt aus den b besten Richtungen, geteilt durch
    die Streuung ihrer Kosten. gleiche_stoerung: beide Episoden eines Paars sehen dieselbe Störung und denselben Start."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    K = _start_k(K0, L)
    je = 2 * N * T
    paare_ids = welt_ids(laeufe, N).reshape(L, N)
    if gleiche_stoerung:
        ids = np.concatenate([paare_ids, paare_ids], axis=1).reshape(-1)
    else:
        ids = welt_ids(laeufe, 2 * N)
    z = np.arange(m * n, dtype=np.uint64)
    aus, it = {}, 0
    for budget in sorted(budgets):
        while (it + 1) * je <= budget:
            d = rng.normal(seed, rng.STROM_SUCHE, paare_ids[..., None], np.uint64(it) * np.uint64(m * n) + z).reshape(L, N, m, n)
            Kpm = np.concatenate([K[:, None] + nu * d, K[:, None] - nu * d], axis=1).reshape(L * 2 * N, m, n)
            C = w.episode(strecke, Kpm, 0.0, T, seed, ids, it)[3]
            with np.errstate(over="ignore", invalid="ignore"):
                c = C.mean(axis=1).reshape(L, 2 * N)
            c = np.where(np.isfinite(c) & (c < 1e30), c, 1e30)
            cp, cm = c[:, :N], c[:, N:]
            rang = np.argsort(np.argsort(np.minimum(cp, cm), axis=1, kind="stable"), axis=1, kind="stable")
            maske = rang < b
            mittel = ((cp + cm) * maske).sum(1) / (2 * b)
            var = (((cp - mittel[:, None]) ** 2 + (cm - mittel[:, None]) ** 2) * maske).sum(1) / (2 * b)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                delta = alpha * np.einsum("ln,lnij->lij", (cp - cm) * maske, d) / (b * np.sqrt(var))[:, None, None]
            K = np.clip(K - np.nan_to_num(delta, posinf=0.0, neginf=0.0), -20, 20)
            it += 1
        aus[budget] = K.copy()
    return aus
