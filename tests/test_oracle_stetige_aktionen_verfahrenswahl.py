"""Orakel: dieselben Zahlen über einen zweiten, unabhängig geschriebenen Rechenweg (DEMO-PLAYBOOK §12).

1. Grundfall und zwei Wagen: die Kennzahlen der Verfahren auf dem Abstimm-Seed müssen die Werte des gemeinsamen Messkerns treffen
   (dort mit eigenem Code gemessen und hier als Zahlen eingetragen).
2. J/J* aus der Lyapunow-Gleichung gegen eine reine Python-Schleife, die die Strecke Schritt für Schritt simuliert.
3. Die schnelle Simulation für Stellgrenze und Sättigung gegen dieselbe reine Python-Schleife mit denselben Würfen.
4. Lagen ohne Abweichung sind bitgleich zum Messkern (die Kette aus zwei Wagen ist der Doppelwagen, c = None ändert nichts)."""

import math

import numpy as np
import pytest

import sav_constants as C
import sav_gekappt
import sav_lagen as L
import sav_rng as rng
import sav_saettigung
import sav_sim
import sav_verfahren as v
import sav_welt as w

# (Lage, Verfahren, Schritte, Einstellung, Median, q90) vom Messkern auf Zufalls-Seed 500 mit 16 Läufen
KERN = [
    ("grund", "reinforce", 1000, dict(sigma=1.0, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4), 1.033163797565975, 1.0578906524054958),
    ("grund", "kritiker", 1000, dict(sigma_e=1.0, jede=50), 1.0002291886343033, 1.0006419706442713),
    ("grund", "modell", 64, dict(sigma_e=2.0), 1.0001354109390608, 1.0004784454226023),
    ("grund", "suche", 4000, dict(alpha=0.1, nu=0.3, N=8, b=4), 1.014585664546844, 1.1070140140149625),
    ("zwei", "reinforce", 1000, dict(sigma=1.0, alpha=0.03, schritt="natur", dmax=0.1, T=20, E=4), 1.1182239187650178, 1.228163293942558),
    ("zwei", "suche", 1000, dict(alpha=0.03, nu=0.3, N=2, b=2), 1.36301040091594, 1.7119321596564916),
]


@pytest.mark.parametrize("lage,verfahren,budget,cfg,median,q90", KERN)
def test_grundfall_und_zwei_wagen_treffen_den_messkern(lage, verfahren, budget, cfg, median, q90):
    lg = L.lage(lage)
    K = L.lernen(lg, verfahren, [budget], np.arange(16), C.SEED_ABSTIMMEN, cfg)[budget]
    z = v.kennzahlen(L.bewerten(lg, K))
    assert z["median"] == pytest.approx(median, rel=1e-6) and z["q90"] == pytest.approx(q90, rel=1e-6) and z["instabil"] == 0


def _schleife(K, seed, laeufe, T, einlauf, s, u_max=None, c=None):
    """Mittlere Kosten je Schritt nach dem Einlauf, reine Python-Schleife über den Wagen (A = [[1,1],[0,1]], B = [0;1], Q = I, R = 1)."""
    k1, k2 = float(K[0]), float(K[1])
    start = w.start(w.wagen(s), seed, np.arange(laeufe), 0)
    summe = 0.0
    for i in range(laeufe):
        x, y = float(start[i, 0]), float(start[i, 1])
        wuerfe = rng.normal(seed, rng.STROM_STOERUNG, i, np.arange(T))
        teil = 0.0
        for t in range(T):
            u = -(k1 * x + k2 * y)
            if u_max is not None:
                u = min(max(u, -u_max), u_max)
            wirk = u if c is None else u / math.sqrt(1.0 + (u / c) ** 2)
            if t >= einlauf:
                teil += x * x + y * y + u * u
            v_ = wirk + s * float(wuerfe[t])
            x, y = x + y, y + v_
        summe += teil / (T - einlauf)
    return summe / laeufe


def test_formel_gegen_reine_schleife():
    st = w.wagen()
    K = 0.8 * w.riccati(st)[1]
    sim = _schleife(K[0], 9001, 400, 400, 100, st.s)
    assert w.kosten(st, K) / w.kosten_optimal(st) == pytest.approx(sim / w.kosten_optimal(st), rel=0.03)


@pytest.mark.parametrize("u_max,c", [(0.2, None), (None, 1.0), (0.3, 1.0), (None, None)])
def test_schnelle_simulation_gegen_reine_schleife(u_max, c):
    st = w.wagen(u_max=u_max)
    Ks = np.array([[[0.2, 0.5]], [[0.5, 1.1]], [[0.05, 0.3]]])
    schnell = sav_sim.kosten_viele(st, Ks, c, seed=77, laeufe=20, T=80, einlauf=30, block=2)
    for K, wert in zip(Ks, schnell):
        assert wert == pytest.approx(_schleife(K[0], 77, 20, 80, 30, st.s, u_max, c), rel=1e-12)


def test_simulation_ohne_saettigung_ist_die_des_messkerns():
    st = w.wagen(u_max=0.2)
    K = np.array([[0.2, 0.6]])
    a = sav_sim.kosten_viele(st, K[None, ...], None, seed=9001, laeufe=200, T=200, einlauf=100)[0]
    b = w.kosten_simuliert(st, lambda x: w.linear(K, x), seed=9001, laeufe=200, T=200, einlauf=100)
    assert a == pytest.approx(b, rel=1e-12)


def test_kette_aus_zwei_wagen_ist_der_doppelwagen_und_grundfall_ist_der_wagen():
    a, b = L.wagen_kette(2), w.doppelwagen()
    for name in ("A", "B", "Q", "R"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert (a.s, a.u_max, a.s_start) == (b.s, b.u_max, b.s_start)
    g = L.lage("grund")
    assert np.array_equal(g.strecke.A, w.wagen().A) and np.array_equal(g.K0, 0.6 * w.riccati(w.wagen())[1])


@pytest.mark.parametrize("fn,kw", [("reinforce", dict(sigma=0.3, alpha=0.05)), ("kritiker_regel", {}), ("modell_lqr", {}), ("suche", dict(alpha=0.05, nu=0.1))])
def test_ohne_saettigung_bitgleich_zum_messkern(fn, kw):
    """Die zweite Kopie des Verfahrensmoduls mit c = None rechnet dieselben Zahlen wie das Original."""
    st = w.wagen()
    K0 = 0.6 * w.riccati(st)[1]
    assert sav_saettigung.verfahren(None) is v
    modul = sav_saettigung.verfahren(1e18)                  # praktisch keine Sättigung, aber die ausgetauschte Welt
    a = getattr(v, fn)(st, K0, [800], np.arange(3), 4, **kw)[800]
    b = getattr(modul, fn)(st, K0, [800], np.arange(3), 4, **kw)[800]
    assert b == pytest.approx(a, rel=1e-9)


def test_saettigung_wirkt_und_kosten_zaehlen_die_befohlene_stellgroesse():
    st = w.wagen()
    x = np.array([[1.0, 0.5]])
    u = np.array([[2.0]])
    neu, kosten = sav_saettigung.uebergang(st, x, u, np.zeros((1, 1)), 1.0)
    wirk = 2.0 / math.sqrt(5.0)
    assert neu[0].tolist() == pytest.approx([1.5, 0.5 + wirk]) and kosten[0] == pytest.approx(1.0 + 0.25 + 4.0)


def test_gekappter_kritiker_ohne_grenze_ist_der_des_messkerns():
    st = w.wagen()
    K0 = 0.6 * w.riccati(st)[1]
    a = v.kritiker_regel(st, K0, [800], np.arange(3), 6, sigma_e=1.0, jede=50)[800]
    b = sav_gekappt.kritiker_gekappt(st, K0, [800], np.arange(3), 6, sigma_e=1.0, jede=50)[800]
    assert b == pytest.approx(a, rel=1e-6)


def test_gekappt_unterscheidet_sich_unter_der_grenze():
    st = w.wagen(u_max=0.2)
    K0 = 0.6 * w.riccati(w.wagen())[1]
    a = v.kritiker_regel(st, K0, [800], np.arange(3), 6, sigma_e=0.3, jede=100)[800]
    b = sav_gekappt.kritiker_gekappt(st, K0, [800], np.arange(3), 6, sigma_e=0.3, jede=100)[800]
    assert not np.allclose(a, b)
