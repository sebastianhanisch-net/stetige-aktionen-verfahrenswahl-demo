"""Prüfungen der kopierten Messkern-Teile, die diese Demo benutzt: Zufall, Strecke, Verfahren."""

import math

import numpy as np
import pytest

import sav_rng as rng
import sav_verfahren as v
import sav_welt as w

WAGEN = w.wagen()
K_OPT = w.riccati(WAGEN)[1]
K0 = 0.6 * K_OPT


def _splitmix_rein(seed, i):
    maske = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & maske
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & maske
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & maske
    return z ^ (z >> 31)


def test_splitmix_gegen_reine_ganzzahlrechnung():
    assert tuple(int(x) for x in rng.splitmix_u64(0, np.arange(3))) == rng.REFERENZ_SEED0
    idx = [0, 1, 5, 1 << 40, (1 << 48) + 7]
    assert [int(x) for x in rng.splitmix_u64(1234567, np.array(idx, dtype=np.uint64))] == [_splitmix_rein(1234567, i) for i in idx]


def test_eigener_logarithmus_und_normalquantile():
    x = np.concatenate([np.linspace(1e-12, 1.0, 5001), np.array([1e-300, 0.5, 2.0, 1e10])])
    assert np.max(np.abs(rng.ln(x) - np.log(x)) / np.maximum(1.0, np.abs(np.log(x)))) < 1e-15
    for p in (1e-10, 0.001, 0.02425, 0.1, 0.5, 0.9, 0.975, 0.999, 1 - 1e-10):
        q = float(rng.normal_aus_uniform(p))
        assert 0.5 * math.erfc(-q / math.sqrt(2)) == pytest.approx(p, rel=1e-6, abs=1e-12)


def test_normalwerte_momente_und_stapelung():
    z = rng.normal(1, rng.STROM_STOERUNG, 0, np.arange(200_000))
    assert abs(z.mean()) < 0.008 and abs(z.std() - 1) < 0.008 and abs((z ** 4).mean() - 3) < 0.08
    alle = rng.normal(7, rng.STROM_START, np.arange(10), 3)
    assert np.array_equal(alle[4:6], rng.normal(7, rng.STROM_START, np.arange(4, 6), 3))


def test_wagen_stimmt_mit_der_regelungs_linie():
    P, _ = w.riccati(WAGEN)
    assert P[0, 0] == pytest.approx(2.94712, abs=1e-5)


@pytest.mark.parametrize("strecke", [w.wagen(), w.doppelwagen()], ids=lambda s: s.name)
def test_optimum_ist_minimum_und_formel_gegen_simulation(strecke):
    _, K = w.riccati(strecke)
    assert np.max(np.abs(w.gradient(strecke, K))) < 1e-8
    K2 = K * 0.8
    assert w.kosten(strecke, K2) > w.kosten_optimal(strecke)
    assert w.kosten_simuliert(strecke, lambda x: w.linear(K2, x)) == pytest.approx(w.kosten(strecke, K2), rel=0.02)


def test_instabil_ist_unendlich_und_klemmen():
    assert w.kosten(WAGEN, [[0.0, 0.0]]) == float("inf")
    st = w.wagen(u_max=0.5)
    X, U, E, C = w.episode(st, w.riccati(st)[1], 1.0, 30, 3, np.arange(4), 2)
    assert X.shape == (4, 31, 2) and U.shape == E.shape == (4, 30, 1) and np.abs(U).max() > 0.5
    u = np.clip(U[:, 0], -0.5, 0.5)
    assert C[:, 0] == pytest.approx((X[:, 0] ** 2).sum(1) + u[:, 0] ** 2)


def test_episode_gegen_schritt_fuer_schritt():
    st = w.wagen(u_max=0.5)
    lauf = np.array([3, 17, 40])
    X, U, E, C = w.episode(st, K0, 0.3, 7, 11, lauf, 4)
    x = w.start(st, 11, lauf, 4)
    for t in range(7):
        g = 4 * 7 + t
        eps = rng.normal(11, rng.STROM_POLITIK, lauf, g)
        u = w.linear(K0, x)
        u[:, 0] += 0.3 * eps
        x_neu, c = w.schritt(st, x, u, 11, lauf, g)
        assert np.array_equal(U[:, t], u) and np.array_equal(C[:, t], c) and np.array_equal(X[:, t + 1], x_neu)
        x = x_neu


VERFAHREN = {
    "reinforce": lambda laeufe, b: v.reinforce(WAGEN, K0, b, laeufe, 5, sigma=0.3, alpha=0.05),
    "kritiker": lambda laeufe, b: v.kritiker_regel(WAGEN, K0, b, laeufe, 5),
    "modell": lambda laeufe, b: v.modell_lqr(WAGEN, K0, b, laeufe, 5),
    "suche": lambda laeufe, b: v.suche(WAGEN, K0, b, laeufe, 5, alpha=0.05, nu=0.1),
}


@pytest.mark.parametrize("name", list(VERFAHREN))
def test_lauf_haengt_nicht_von_den_anderen_ab(name):
    alle = VERFAHREN[name](np.arange(4), [1600, 3200])
    einer = VERFAHREN[name](np.array([2]), [3200])
    assert alle[3200][2] == pytest.approx(einer[3200][0], rel=1e-9)
    assert not np.array_equal(alle[1600], alle[3200])


@pytest.mark.parametrize("name,budget,grenze", [("reinforce", 20_000, 1.05), ("kritiker", 1_000, 1.02), ("modell", 64, 1.05), ("suche", 32_000, 1.10)])
def test_jedes_verfahren_kommt_an(name, budget, grenze):
    aus = VERFAHREN[name](np.arange(8), [budget])
    z = v.kennzahlen(v.kosten_verhaeltnis(WAGEN, aus[budget]))
    assert z["median"] <= grenze and z["instabil"] == 0


def test_kennzahlen_zaehlen_instabile_getrennt():
    z = v.kennzahlen(np.array([1.0, 1.1, 1.2, np.inf, np.nan]))
    assert z == dict(median=1.2, q90=np.inf, instabil=0.4)
    assert v.kosten_verhaeltnis(WAGEN, np.array([K_OPT, 0 * K_OPT, np.nan * K_OPT]))[0] == pytest.approx(1.0)
