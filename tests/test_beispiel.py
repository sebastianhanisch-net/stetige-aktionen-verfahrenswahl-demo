"""Wachsendes Beispiel und Handrechnung der Schritte: wie oft ein Verfahren seine Regel verbessert."""

import numpy as np
import pytest

import sav_beispiel as B
import sav_constants as C
import sav_lagen as L
import sav_welt as w


def test_handbeispiel_der_schritte():
    """1 000 Schritte: REINFORCE mit 4 Episoden zu 20 Schritten verbessert 12-mal (1000 // 80), die Suche mit 8 Richtungen je zweimal 50
    Schritten einmal (1000 // 800), der Kritiker mit „alle 50“ 20-mal, das Modell schätzt einmal aus 1 000 Gleichungen je Zustandszeile."""
    assert "12 Verbesserungen" in B.budgetrechnung(1000, "reinforce", dict(E=4, T=20))
    assert B.budgetrechnung(1000, "suche", dict(N=8, T=50)).endswith("1 Verbesserung")
    assert "20 Verbesserungen" in B.budgetrechnung(1000, "kritiker", dict(jede=50, t_ep=50))
    assert "eine Schätzung aus 1000 Schritten" in B.budgetrechnung(1000, "modell", dict(T=50))


def test_suche_mit_acht_richtungen_verbraucht_achthundert_schritte_je_verbesserung():
    lg = L.lage("grund")
    cfg = dict(alpha=0.1, nu=0.3, N=8, b=4, T=50)
    K = L.lernen(lg, "suche", [799, 800], np.arange(2), 3, cfg)
    assert np.array_equal(K[799][0], lg.K0) and not np.array_equal(K[800][0], lg.K0)


@pytest.mark.parametrize("lage", C.LAGEN)
def test_ein_lauf_je_verfahren_ist_berechenbar_und_haengt_am_seed(lage):
    for verfahren in L.verfahren_liste(lage):
        g = B.lauf(lage, verfahren, 1000, 1000)
        assert g.K.shape == (L.lage(lage).strecke.m, L.lage(lage).strecke.n)
        assert g.ratio == np.inf or g.ratio >= 0.9


def test_lauf_ist_der_erste_lauf_der_messung():
    """Laufnummer 0 mit Zufalls-Seed 1000 ist der erste Einzelwert der gespeicherten Messung."""
    import sav_daten as D
    for lage, verfahren in (("grund", "modell"), ("grund", "reinforce")):
        g = B.lauf(lage, verfahren, 1000, 1000)
        gespeichert = D.eintrag(lage, verfahren, 1000)["werte"][0]
        assert g.ratio == pytest.approx(gespeichert, abs=2e-5)


def test_fahrt_beginnt_am_start_und_kommt_mit_der_besten_regel_zurueck():
    K = w.riccati(w.wagen())[1]
    xs = B.fahrt("grund", K, 5)
    assert xs.shape == (C.LIVE_SCHRITTE + 1, 2)
    assert np.array_equal(xs[0], w.start(w.wagen(), 5, np.array([0]), 0)[0])
    assert abs(xs[-1, 0]) < 2.0


def test_fahrt_bricht_bei_weglaufen_ab_statt_zu_ueberlaufen():
    xs = B.fahrt("grund", np.array([[-5.0, -5.0]]), 1)
    assert len(xs) < C.LIVE_SCHRITTE + 1 and np.all(np.isfinite(xs[:-1]))
