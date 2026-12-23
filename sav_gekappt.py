"""Gegenfassung des Kritikers unter der Stellgrenze: als nächste Aktion bewertet er die abgeschnittene clip(-Kx'), nicht -Kx' wie der Messkern.

Die abgeschnittene Aktion ist nicht linear in K, deshalb wird bei jeder Verbesserung der ganze Speicher neu durchlaufen. Die Rechnung stammt aus
der Demo „Ein Kritiker liefert die Richtung“; `t_ep` (Episodenlänge) ist hier wählbar."""

import numpy as np

import sav_rng as rng
import sav_verfahren as v
import sav_welt as w


def kritiker_gekappt(strecke: w.Strecke, K0, budgets, laeufe, seed: int, *, sigma_e: float, jede: int, t_ep: int = 50,
                     ridge: float = 1e-9) -> dict:
    """Wie `sav_verfahren.kritiker_regel(regel="gierig")`, nur mit abgeschnittener Zielaktion. Rückgabe {budget: K (L, m, n)}."""
    laeufe = np.asarray(laeufe)
    L, n, m = len(laeufe), strecke.n, strecke.m
    d = n + m
    paare = v._paare(d)
    p = len(paare)
    K = np.broadcast_to(np.asarray(K0, dtype=np.float64), (L,) + np.asarray(K0).shape).copy()
    PHI, XN, Cs = np.zeros((max(budgets), L, p)), np.zeros((max(budgets), L, n)), np.zeros((max(budgets), L))
    x = w.start(strecke, seed, laeufe, 0)
    aus, t = {}, 0
    with np.errstate(over="ignore", invalid="ignore"):
        for budget in sorted(budgets):
            while t < budget:
                if t > 0 and t % t_ep == 0:
                    x = w.start(strecke, seed, laeufe, t // t_ep)
                u = w.linear(K, x)
                for j in range(m):
                    u[:, j] += sigma_e * rng.normal(seed, rng.STROM_POLITIK, laeufe, t * m + j)
                xn, c = w.schritt(strecke, x, u, seed, laeufe, t)
                PHI[t] = v._quad(np.concatenate([x, w.klemme(strecke, u)], axis=1))
                XN[t], Cs[t] = xn, c
                weg = ~np.all(np.abs(xn) < 1e3, axis=1)
                x = np.where(weg[:, None], w.start(strecke, seed, laeufe, 100_000 + t), xn) if weg.any() else xn
                t += 1
                if t % jede:
                    continue
                ziel = w.klemme(strecke, -np.einsum("lmn,tln->tlm", K, XN[:t]))            # die abgeschnittene Zielaktion
                diff = PHI[:t] - v._quad(np.concatenate([XN[:t], ziel], axis=2))
                A = np.zeros((L, p + 1, p + 1))
                A[:, :p, :p] = np.einsum("tli,tlj->lij", PHI[:t], diff, optimize=True)
                A[:, p, :p] = diff.sum(0)
                A[:, :p, p] = PHI[:t].sum(0)
                A[:, p, p] = t
                r = np.zeros((L, p + 1))
                r[:, :p] = np.einsum("tli,tl->li", PHI[:t], Cs[:t], optimize=True)
                r[:, p] = Cs[:t].sum(0)
                A = A + ridge * t * np.eye(p + 1)
                try:
                    th = np.linalg.solve(A, r[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    th = np.stack([np.linalg.lstsq(A[k], r[k], rcond=None)[0] for k in range(L)])
                H = np.zeros((L, d, d))
                for k, (i, j) in enumerate(paare):
                    H[:, i, j] = H[:, j, i] = th[:, k] if i == j else th[:, k] / 2
                Huu, Hux = H[:, n:, n:], H[:, n:, :n]
                ok = np.all(np.isfinite(H), axis=(1, 2))
                ok = ok & (np.linalg.eigvalsh(np.where(ok[:, None, None], Huu, np.eye(m))).min(axis=1) > 1e-9)
                neu = K.copy()
                if ok.any():
                    neu[ok] = np.linalg.solve(Huu[ok], Hux[ok])
                K = K + np.nan_to_num(neu - K)
            aus[budget] = K.copy()
    return aus
