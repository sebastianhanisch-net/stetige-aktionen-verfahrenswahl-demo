"""Jede Zahl der README steht in `sav_daten.json`, in den Konstanten oder wird hier nachgerechnet.

Die Tabellen werden aus den Daten gebildet und müssen wörtlich in der README stehen; die Zahlen im Fließtext werden einzeln geprüft."""

from pathlib import Path

import numpy as np
import pytest

import sav_constants as C
import sav_daten as D
import sav_evaluation as ev
import sav_lagen as L
import sav_messung as M
import sav_tabellen as T
import sav_verfahren as v
import sav_welt as w

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
GLATT = " ".join(README.split())


def steht(text: str):
    assert " ".join(text.split()) in GLATT, text


def med(lage, verfahren, budget):
    return D.eintrag(lage, verfahren, budget)["mess"][0]["median"]


def q90(lage, verfahren, budget, seed=0):
    return D.eintrag(lage, verfahren, budget)["mess"][seed]["q90"]


def weg(lage, verfahren, budget):
    return D.eintrag(lage, verfahren, budget)["mess"][0]["instabil"]


@pytest.mark.parametrize("tabelle", [T.tabelle_schwellen(), T.tabelle_budget(1000), T.tabelle_budget(16000), T.tabelle_wahlregel()],
                         ids=["schwellen", "1000", "16000", "wahlregel"])
def test_tabellen_stehen_woertlich_in_der_readme(tabelle):
    assert tabelle in README


def test_modell_zuerst_in_den_sechs_lagen_ohne_stellgrenze_auf_allen_seeds():
    for lage in C.LAGEN:
        if lage == "grenze":
            continue
        s = D.schwellen(lage)
        for i in range(len(C.SEEDS_MESSEN)):
            andere = [ev._s(s[n][i]) for n in C.VERFAHREN if n != "modell"]
            assert ev._s(s["modell"][i]) < min(andere), (lage, i)
    steht("In den sechs Lagen ohne Stellgrenze erreichte das Modell es mit den wenigsten Schritten")


def test_an_der_stellgrenze_erreicht_keines_das_ziel_auf_keinem_seed():
    assert all(x is None for werte in D.schwellen("grenze").values() for x in werte)
    steht("An der engen Stellgrenze |u| ≤ 0,2 hält mit den je Schrittzahl gewählten Einstellungen keines der Verfahren das Ziel dauerhaft; der "
          "Gradient kommt knapp heran.")
    assert round(q90("grenze", "reinforce", 32000, seed=1), 3) == 1.085


def test_der_zweite_platz_kritiker_gegen_gradient():
    for lage in ("grund", "zwei", "vier", "stoerung"):
        s = D.schwellen(lage)
        assert all(ev._s(s["kritiker"][i]) < ev._s(s["reinforce"][i]) for i in range(3)), lage
    for lage in ("start0", "saett"):                        # Kritiker hinter dem Gradienten
        s = D.schwellen(lage)
        assert all(ev._s(s["kritiker"][i]) > ev._s(s["reinforce"][i]) for i in range(3)), lage
    g, z, vi = D.schwellen("grund"), D.schwellen("zwei"), D.schwellen("vier")
    assert g["reinforce"][0] / g["kritiker"][0] == pytest.approx(31.25) and z["reinforce"][0] / z["kritiker"][0] == 62.5
    assert vi["reinforce"][0] / vi["kritiker"][0] == 62.5
    assert g["reinforce"][2] / g["kritiker"][2] == 62.5
    steht("Auf Seed 1000 braucht der Kritiker rund ein Dreißigstel (Grundfall; auf Seed 3000 ein Sechzigstel) bis ein Sechzigstel (2 und 4 Wagen) "
          "der Schritte des Gradienten.")


def test_start_mit_k_null():
    s = D.schwellen("start0")
    assert s["modell"] == [8, 8, 8] and s["reinforce"] == [4000, 2000, 4000] and s["suche"] == [4000, 2000, 4000] and s["kritiker"] == [None] * 3
    anteile = [weg("start0", "kritiker", b) for b in C.BUDGETS if b >= 256]
    assert round(100 * min(anteile)) == 31 and round(100 * max(anteile)) == 44
    assert max(med("start0", "kritiker", b) for b in C.BUDGETS if b >= 1000) <= 1.001
    alle = [D.eintrag("start0", "kritiker", b)["mess"][s]["instabil"] for b in C.BUDGETS if b >= 256 for s in range(3)]
    assert round(100 * min(alle)) == 25 and round(100 * max(alle)) == 47
    assert max(D.eintrag("start0", "kritiker", b)["mess"][s]["median"] for b in C.BUDGETS if b >= 1000 for s in range(3)) <= 1.001
    steht("Bei 256 bis 64 000 Schritten laufen auf Seed 1000 31 bis 44 % seiner Läufe weg (alle drei Seeds: 25 bis 47 %), obwohl sein Median ab "
          "1 000 Schritten höchstens 1,001 ist.")


def test_saettigung():
    s = D.schwellen("saett")
    assert (s["modell"][0], s["reinforce"][0], s["suche"][0], s["kritiker"][0]) == (64, 512, 8000, None)
    werte = [q90("saett", "kritiker", b) for b in C.BUDGETS if b >= 2000]
    assert (round(min(werte), 3), round(max(werte), 3)) == (1.085, 1.121) and werte[-1] > 1.10
    assert all(D.eintrag("saett", "modell", b)["cfg"]["sigma_e"] == 0.1 for b in C.BUDGETS if b >= 32)
    assert round(med("saett", "modell", 16000), 3) == 1.012 and round(med("saett", "reinforce", 16000), 3) == 1.004
    steht("Median 1,012 bei 16 000 Schritten, der Gradient 1,004.")
    steht("von 2 000 bis 64 000 Schritten zwischen 1,085 und 1,121, auch bei 64 000 noch über 1,10.")


@pytest.mark.parametrize("T_,erwartet", [(10, 2.87), (50, 3.05)])
def test_saettigung_modell_mit_grosser_erkundung(T_, erwartet):
    werte = M.messen("saett", "modell", dict(sigma_e=2.0, T=T_), [1000], C.SEED_ANZEIGE)[1000]
    assert v.kennzahlen(werte)["median"] == pytest.approx(erwartet, abs=0.02)
    steht("bei 2,87 (Versuche zu 10 Schritten) und 3,05 (zu 50 Schritten)")


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_saettigung_modell_kommt_ab_sigma_eins_nie_an(sigma):
    """„Dauerhaft“ verlangt auch 64 000 Schritte: liegt q90 dort über 1,10, ist die Schwelle nie erreicht (alle Versuchslängen)."""
    for T_ in C.EPISODENLAENGEN:
        z = M.kz(M.messen("saett", "modell", dict(sigma_e=sigma, T=T_), [C.BUDGETS[-1]], C.SEED_ANZEIGE)[C.BUDGETS[-1]])
        assert ev.wert(z["q90"]) > C.SCHWELLE, (sigma, T_)
    steht("mit σ = 1 oder 2 erreicht es 1,10 bis 64 000 Schritte nicht")


def test_stoerung_und_vier_wagen():
    s = D.schwellen("stoerung")
    assert (s["modell"][0], s["kritiker"][0], s["reinforce"][0], s["suche"][0]) == (16, 128, 2000, 2000) and s["kritiker"][1] == 64
    assert D.schwellen("vier")["kritiker"] == [256] * 3
    steht("Modell ab 16, Kritiker ab 128 (Seed 2000: 64), Gradient und Zufallssuche ab 2 000.")


def test_enge_stellgrenze_im_einzelnen():
    lg = L.lage("grenze")
    start = L.bewerten(lg, lg.K0[None, ...])[0]
    assert round(float(start), 2) == 2.71
    assert all(2.65 <= med("grenze", "modell", b) <= 2.8 for b in C.BUDGETS if b >= 1000)
    assert round(med("grenze", "reinforce", 1000), 2) == 1.09 and round(med("grenze", "reinforce", 16000), 2) == 1.03
    for b in C.BUDGETS:
        if b >= 512:
            andere = [med("grenze", n, b) for n in L.verfahren_liste("grenze") if n != "reinforce"]
            assert med("grenze", "reinforce", b) < min(andere), b
    kurve = {b: q90("grenze", "reinforce", b) for b in C.BUDGETS}
    assert min(kurve.values(), key=lambda x: x) == kurve[32000] and round(kurve[32000], 2) == 1.11 and round(kurve[64000], 2) == 1.60
    assert round(q90("grenze", "kritiker", 1000), 1) == 29.9 and round(q90("grenze", "kritiker", 16000), 1) == 11.6
    anteile = [weg("grenze", "kritiker_gekappt", b) for b in C.BUDGETS if b >= 256]
    assert round(100 * min(anteile)) == 19 and round(100 * max(anteile)) == 31
    alle = [D.eintrag("grenze", "kritiker_gekappt", b)["mess"][s]["instabil"] for b in C.BUDGETS if b >= 256 for s in range(3)]
    assert round(100 * min(alle)) == 19 and round(100 * max(alle)) == 47
    steht("**Kritiker gekappt:** ab 256 Schritten laufen auf Seed 1000 19 bis 31 % der Läufe weg (alle drei Seeds: 19 bis 47 %).")
    andere = [q90("grenze", "kritiker", b, seed=s) for b in (1000, 16000) for s in (1, 2)]
    assert (round(min(andere), 1), round(max(andere), 1)) == (4.7, 17.5)
    steht("(andere Seeds: 4,7 bis 17,5)")


def test_riccati_regel_der_wahren_strecke_liegt_unter_der_grenze_bei_272():
    lg = L.lage("grenze")
    K = w.riccati(w.wagen())[1]
    assert round(float(L.bewerten(lg, K[None, ...])[0]), 2) == 2.72
    steht("Auch die Riccati-Regel der wahren Strecke liegt abgeschnitten bei 2,72")


def test_die_fuer_32000_gewaehlte_einstellung_bleibt_bei_64000_nah_am_ziel():
    cfg = D.eintrag("grenze", "reinforce", 32000)["cfg"]
    assert cfg != D.eintrag("grenze", "reinforce", 64000)["cfg"]
    z = M.kz(M.messen("grenze", "reinforce", cfg, [64000], C.SEED_ANZEIGE)[64000])
    assert z["q90"] == pytest.approx(1.09, abs=0.006)
    steht("Die für 32 000 gewählte Einstellung, bis 64 000 weitergeführt, hat q90 1,09.")


def test_gradient_gegen_zufallssuche():
    for lage in ("zwei", "vier", "start0", "stoerung"):
        s = D.schwellen(lage)
        assert s["reinforce"][0] == s["suche"][0], lage
    g = D.schwellen("grund")
    assert (g["reinforce"][0], g["suche"][0], g["reinforce"][2], g["suche"][2]) == (1000, 4000, 2000, 1000)
    q = T.schwellen_q90_wahl("saett")
    assert (q["reinforce"], q["suche"]) == (1000, 2000)
    steht("Bei Sättigung ist es 512 gegen 8 000; mit der Wahl nach q90 wäre es 1 000 gegen 2 000.")


def test_rand_des_gitters():
    for verfahren, erwartet in (("modell", 71), ("kritiker", 56)):
        cfgs = [z["cfg"]["sigma_e"] for lage in C.LAGEN if lage != "saett" for z in D.zeilen(lage, verfahren).values()]
        assert len(cfgs) == 84 and sum(s == 2.0 for s in cfgs) == erwartet and max(C.MODELL_SIGMA) == max(C.KRITIKER_SIGMA) == 2.0
    steht("beim Modell in 71 und beim ungekappten Kritiker in 56 von 84 Fällen")


def test_vergleichswerte_und_messplan():
    steht("die beste gefundene Gitterregel (0,8244)")
    steht("die beste gefundene lineare Regel (0,1979)")
    assert ev.komma(C.J_STERN_GRENZE, 4) == "0,8244" and ev.komma(C.J_STERN_SAETT, 4) == "0,1979"
    assert C.MESS_SIM == dict(seed=9001, laeufe=4000, T=600, einlauf=100)
    assert (C.SEED_ABSTIMMEN, C.LAEUFE_ABSTIMMEN, C.SEEDS_MESSEN, C.LAEUFE_MESSEN) == (500, 16, (1000, 2000, 3000), 32)
    assert C.BUDGETS == (8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000)
    assert (C.WEG_AB, C.SCHWELLE, C.STARTFAKTOR, C.GRENZE_UMAX, C.STOERUNG_GROSS, C.STRECKE_S, C.KRITIKER_ABSTIMMEN_BIS) == (
        100.0, 1.10, 0.6, 0.2, 1.0, 0.2, 16000)


def test_vergleichswert_der_saettigung_wird_von_der_besten_linearen_regel_getroffen():
    K = np.array(C.K_BESTE_SAETT)[None, ...]
    lg = L.lage("saett")
    assert L.bewerten(lg, K)[0] == pytest.approx(1.0, abs=2e-4)


def test_stichproben_werden_mit_den_gespeicherten_einstellungen_neu_gerechnet():
    """Einige Messpunkte mit der unveränderten Rechnung (ohne Beschleunigung) nachrechnen."""
    for lage, verfahren, budget in (("grund", "modell", 64), ("grund", "kritiker", 256), ("zwei", "reinforce", 1000), ("start0", "suche", 1000),
                                    ("saett", "modell", 1000), ("grenze", "reinforce", 1000), ("stoerung", "kritiker", 512)):
        e = D.eintrag(lage, verfahren, budget)
        werte = M.messen(lage, verfahren, e["cfg"], [budget], C.SEED_ANZEIGE)[budget]
        z = M.kz(werte)
        for key in ("median", "q90", "instabil"):
            if e["mess"][0][key] is None:
                assert z[key] is None
            else:
                assert z[key] == pytest.approx(e["mess"][0][key], rel=1e-3), (lage, verfahren, budget, key)


def test_wagen_ist_die_strecke_der_reihe():
    assert np.array_equal(L.lage("grund").strecke.A, w.wagen().A)
