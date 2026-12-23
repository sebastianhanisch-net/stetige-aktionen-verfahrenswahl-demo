"""Randfälle: nicht schätzbare oder instabile Regeln, die 100er-Grenze, Schrittzahlen ohne Verbesserung, Adresszeile, Daten."""

import numpy as np
import pytest

import sav_constants as C
import sav_daten as D
import sav_lagen as L
import sav_messung as M
import sav_presets as P
import sav_welt as w


def test_nicht_endliche_und_instabile_regeln_sind_unendlich():
    lg = L.lage("grund")
    K = np.array([[[np.nan, 1.0]], [[0.0, 0.0]], [[0.4, 1.2]]])
    r = L.bewerten(lg, K)
    assert r[0] == np.inf and r[1] == np.inf and np.isfinite(r[2])


def test_simulierte_lage_zaehlt_ab_dem_hundertfachen_als_weggelaufen():
    lg = L.lage("grenze")
    K = np.array([[[np.inf, 1.0]], [[2e6, 1.0]], [[0.0, 0.0]], [[0.21, 1.13]]])
    r = L.bewerten(lg, K, dict(seed=9001, laeufe=100, T=300, einlauf=100))
    assert r[0] == np.inf and r[1] == np.inf and r[2] == np.inf and 0.9 < r[3] < 1.2


def test_ohne_grenze_und_saettigung_gibt_es_keine_hunderter_grenze():
    """Eine gerade noch stabile Regel kostet weit über das Hundertfache und bleibt trotzdem eine Zahl (README, Zählregel)."""
    lg = L.lage("start0")
    wert = L.bewerten(lg, np.array([[[1e-4, 2e-4]]]))[0]
    assert np.isfinite(wert) and wert > C.WEG_AB
    zeile = D.eintrag("start0", "suche", 64)["werte"]
    assert sum(x is None for x in zeile) == 27 and sum(x is not None and x > C.WEG_AB for x in zeile) == 5


def test_die_hundert_gilt_einschliesslich():
    """Genau das Hundertfache zählt noch als Zahl, erst darüber als weggelaufen."""
    werte = np.array([C.WEG_AB, C.WEG_AB * (1 + 1e-9)])
    assert np.where(werte > C.WEG_AB, np.inf, werte).tolist() == [C.WEG_AB, np.inf]


def test_start_mit_k_null_ist_instabil_und_die_startregel_stimmt_sonst():
    assert np.all(L.lage("start0").K0 == 0) and w.kosten(L.lage("start0").strecke, L.lage("start0").K0) == float("inf")
    g = L.lage("grund")
    assert w.kosten(g.strecke, g.K0) / w.kosten_optimal(g.strecke) == pytest.approx(1.4440303, rel=1e-6)


def test_budget_unter_einer_verbesserung_bleibt_bei_der_startregel():
    lg = L.lage("grund")
    for verfahren, cfg in (("reinforce", dict(sigma=1.0, alpha=0.03, T=20, E=4)), ("suche", dict(alpha=0.1, nu=0.3, N=2, b=2, T=20)),
                           ("kritiker", dict(sigma_e=1.0, jede=50))):
        K = L.lernen(lg, verfahren, [8], np.arange(2), 1, cfg)[8]
        assert np.array_equal(K[0], lg.K0), verfahren


def test_modell_ohne_genug_daten_ist_nicht_schaetzbar():
    """Ein Wagen hat 3 Unbekannte je Zustandszeile: aus 2 Schritten geht es nicht."""
    lg = L.lage("grund")
    K = L.lernen(lg, "modell", [2], np.arange(2), 1, dict(sigma_e=1.0, T=50))[2]
    assert np.all(L.bewerten(lg, K) == np.inf)


@pytest.mark.parametrize("text,erwartet", [("1000", 1000), ("900", 1000), ("5", 8), ("99999", 64000), ("x", None)])
def test_adresszeile_rastet_auf_stufen_ein(text, erwartet):
    assert P.einrasten(P.SETTING_SPECS["budget"], text) == erwartet


def test_adresszeile_auswahl_und_grenzen():
    assert P.einrasten(P.SETTING_SPECS["lage"], "grenze") == "grenze" and P.einrasten(P.SETTING_SPECS["lage"], "mars") is None
    assert P.einrasten(P.SETTING_SPECS["seed"], "-3") == 0 and P.einrasten(P.SETTING_SPECS["seed"], str(10**9)) == C.SEED_MAX


def test_waehlen_nimmt_oberhalb_der_abstimmung_die_letzte_gerechnete_schrittzahl():
    z = lambda m, i=0.0: {"median": m, "q90": m, "instabil": i}
    erg = [{8: z(1.5), 16: z(1.1)}, {8: z(1.2), 16: z(1.3)}]
    assert M.abstimm_budget(erg, 16) == 16 and M.abstimm_budget(erg, 64000) == 16
    assert M.waehlen(erg, 8, "median") == 1 and M.waehlen(erg, 16, "median") == 0 and M.waehlen(erg, 64000, "median") == 0


def test_waehlen_zieht_stabile_einstellungen_vor():
    erg = [{8: {"median": 1.0, "q90": None, "instabil": 0.25}}, {8: {"median": 1.4, "q90": 1.5, "instabil": 0.2}}]
    assert M.waehlen(erg, 8, "median") == 1          # 25 % weggelaufen ist zu viel, 20 % noch erlaubt


def test_daten_enthalten_jede_lage_jedes_verfahren_jede_schrittzahl():
    for lage in C.LAGEN:
        for verfahren in L.verfahren_liste(lage):
            zeilen = D.zeilen(lage, verfahren)
            assert sorted(map(int, zeilen)) == list(C.BUDGETS), (lage, verfahren)
            for z in zeilen.values():
                assert len(z["mess"]) == len(C.SEEDS_MESSEN) and len(z["werte"]) == C.LAEUFE_MESSEN
