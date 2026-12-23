"""Beschleunigung für das Erzeugerskript und das Beispiel der App.

`aktiviere()` ersetzt vier Funktionen der Kern-Kopien durch Fassungen mit derselben Rechenreihenfolge je Ergebniswert, also bitgleichen Zahlen bei
endlichen Werten: die Regel wird je Zustandsspalte statt je Eintrag gerechnet, Nulleinträge von A, B, Q und R werden übersprungen, die Matrix des
Kritikers wird in einem Zug gebildet, und gleiche Würfe (mehrere Einstellungen nebeneinander mit denselben Laufnummern) werden nur einmal gezogen.
Geprüft in `tests/test_schnell.py`. Die Kern-Dateien bleiben unverändert."""

from contextlib import contextmanager

import numpy as np

import sav_constants as C
import sav_rng as rng
import sav_saettigung
import sav_verfahren as v
import sav_welt as w

_ORIG = (w.linear, w.uebergang, v._t_matrix, rng.normal)


def linear_schnell(K, x):
    K = np.asarray(K, dtype=np.float64)
    if K.ndim == 2:
        K = np.broadcast_to(K, (x.shape[0],) + K.shape)
    u = np.zeros((x.shape[0], K.shape[1]))
    for i in range(x.shape[1]):
        u = u - K[:, :, i] * x[:, i, None]
    return u


_PLAN: dict = {}


def _plan(st):
    schluessel = (st.A.tobytes(), st.B.tobytes(), st.Q.tobytes(), st.R.tobytes())
    if schluessel not in _PLAN:
        nz = lambda M: [(i, j, M[i, j]) for i in range(M.shape[0]) for j in range(M.shape[1]) if M[i, j] != 0.0]
        _PLAN[schluessel] = (nz(st.Q), nz(st.R), nz(st.A), nz(st.B))
    return _PLAN[schluessel]


def uebergang_schnell(st, x, u, stoerung):
    Q, R, A, B = _plan(st)
    u = w.klemme(st, u)
    c = np.zeros(x.shape[0])
    for i, j, wert in Q:
        c = c + wert * x[:, i] * x[:, j]
    for i, j, wert in R:
        c = c + wert * u[:, i] * u[:, j]
    stell = u + st.s * stoerung
    neu = np.zeros_like(x)
    for i, k, wert in A:
        neu[:, i] += wert * x[:, k]
    for i, j, wert in B:
        neu[:, i] += wert * stell[:, j]
    return neu, c


_PAARE: dict = {}


def t_matrix_schnell(K):
    L, m, n = K.shape
    if (m, n) not in _PAARE:
        zp, xp = v._paare(n + m), v._paare(n)
        i = np.array([p[0] for p in zp])[:, None]
        j = np.array([p[1] for p in zp])[:, None]
        a = np.array([p[0] for p in xp])[None, :]
        b = np.array([p[1] for p in xp])[None, :]
        _PAARE[(m, n)] = (i, j, a, b, a == b)
    i, j, a, b, gleich = _PAARE[(m, n)]
    M = np.concatenate([np.broadcast_to(np.eye(n), (L, n, n)), -K], axis=1)
    erst = M[:, i, a] * M[:, j, b]
    # zusammenhängend wie im Kern: das Matrixprodukt danach (BLAS) hängt sonst an der letzten Stelle
    return np.ascontiguousarray(np.where(gleich[None], M[:, i, a] * M[:, j, a], erst + M[:, i, b] * M[:, j, a]))


_BLOCK = 2048
_VORRAT: dict = {}


def normal_schnell(seed, strom, lauf, zaehler):
    lauf = np.asarray(lauf)
    z = np.asarray(zaehler)
    if lauf.ndim == 1 and z.ndim == 0:                  # Schritt für Schritt (Kritiker): die Würfe blockweise auf Vorrat ziehen
        nr, rest = divmod(int(z), _BLOCK)
        schluessel = (seed, strom, nr, lauf.tobytes(), lauf.dtype.str)
        block = _VORRAT.get(schluessel)
        if block is None:
            if len(_VORRAT) > 64:
                _VORRAT.clear()
            zs = np.arange(nr * _BLOCK, (nr + 1) * _BLOCK, dtype=np.uint64)
            block = _VORRAT[schluessel] = _ORIG[3](seed, strom, lauf[None, :], zs[:, None])
        return block[rest].copy()
    if lauf.ndim == 3 and lauf.shape[1:] == (1, 1) and (z.ndim < 3 or z.shape[0] == 1):
        eigene, wo = np.unique(lauf[:, 0, 0], return_inverse=True)
        if len(eigene) < len(lauf):
            return _ORIG[3](seed, strom, eigene[:, None, None], zaehler)[wo]
    return _ORIG[3](seed, strom, lauf, zaehler)


def aktiviere():
    w.linear, w.uebergang, v._t_matrix, rng.normal = linear_schnell, uebergang_schnell, t_matrix_schnell, normal_schnell
    sav_saettigung.verfahren(C.SAETTIGUNG_C)._t_matrix = t_matrix_schnell


def deaktiviere():
    w.linear, w.uebergang, v._t_matrix, rng.normal = _ORIG
    sav_saettigung.verfahren(C.SAETTIGUNG_C)._t_matrix = _ORIG[2]


@contextmanager
def beschleunigt():
    """Für einen Rechenabschnitt einschalten. Schaltet ein zweiter Faden dazwischen ab, rechnet der erste langsamer, aber mit denselben Zahlen."""
    aktiviere()
    try:
        yield
    finally:
        deaktiviere()
