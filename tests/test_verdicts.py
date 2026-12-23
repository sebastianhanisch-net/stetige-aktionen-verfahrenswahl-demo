"""Verdikt-Funktionen an gesetzten Zahlen: jeder Zweig, Grenzfälle, Schreibweisen."""

import pytest

import sav_constants as C
import sav_daten as D
import sav_evaluation as ev


def kz(q90, median=None, instabil=0.0):
    return {"q90": q90, "median": q90 if median is None else median, "instabil": instabil}


def drei(q90, **kw):
    return [kz(q90, **kw) for _ in C.SEEDS_MESSEN]


# ------------------------------------------------------------------ Schreibweisen und Schwellen

def test_schreibweisen():
    assert ev.ganz(64000) == "64 000" and ev.komma(1.5, 3) == "1,500" and ev.anteil(0.156) == "16 %"
    assert ev.jj(None) == "weggelaufen" and ev.jj(1.00123) == "1,001" and ev.jj(12.34) == "12,3" and ev.jj(1234.0) == "1 234"
    assert ev.liste_und(["a"]) == "a" and ev.liste_und(["a", "b", "c"]) == "a, b und c"
    assert ev.schritte_text(None) == "nie bis 64 000" and ev.schritte_text(8) == "höchstens 8" and ev.schritte_text(256) == "256"


def test_schwelle_muss_dauerhaft_gelten():
    q90 = {8: 1.44, 16: 1.05, 32: 1.30, 64: 1.10, 128: 1.02}
    assert ev.erste_schwelle(q90) == 64          # 16 zählt nicht, weil 32 wieder darüber liegt; 1,10 selbst zählt
    assert ev.erste_schwelle({8: 1.44, 16: None}) is None
    assert ev.erste_schwelle({8: 1.0, 16: 1.0}) == 8


def test_schwellen_je_seed():
    zeilen = {"8": {"mess": [kz(1.2), kz(1.0)]}, "16": {"mess": [kz(1.05), kz(None)]}, "32": {"mess": [kz(1.0), kz(1.05)]}}
    assert ev.schwellen_je_seed(zeilen) == [16, 32]


# ------------------------------------------------------------------ E1

def test_e1_vorn():
    k, ampel, text = ev.verdict_e1({"modell": drei(1.01), "reinforce": drei(1.05)})
    assert (k, ampel) == ("vorn", "success") and "Modell, dann rechnen" in text and "1,010" in text


def test_e1_genau_halber_abstand_zaehlt_als_vorn():
    assert ev.verdict_e1({"modell": drei(1.04), "suche": drei(1.08)})[0] == "vorn"
    assert ev.verdict_e1({"modell": drei(1.05), "suche": drei(1.08)})[0] == "gleich"


def test_e1_gleichauf_wenn_beide_nah_am_optimum():
    assert ev.verdict_e1({"modell": drei(1.001), "kritiker": drei(1.015)})[0] == "gleich"
    assert "höchstens 2 %" in ev.verdict_e1({"modell": drei(1.001), "kritiker": drei(1.015)})[2]


def test_e1_keines_erreicht():
    k, ampel, text = ev.verdict_e1({"modell": drei(1.3), "kritiker": drei(None)})
    assert (k, ampel) == ("keines", "warning") and "1,300" in text
    k, ampel, text = ev.verdict_e1({"modell": drei(None), "kritiker": drei(None)})
    assert (k, ampel) == ("keines", "error") and "unendlich" in text


def test_e1_nur_auf_einem_seed_vorn():
    zeilen = {"modell": [kz(1.01), kz(1.2), kz(1.01)], "kritiker": [kz(1.06), kz(1.06), kz(1.06)]}
    k, ampel, text = ev.verdict_e1(zeilen)
    assert (k, ampel) == ("unsicher", "info") and "nicht auf allen" in text


def test_e1_auf_allen_seeds_vorn_aber_nicht_um_den_faktor_zwei():
    zeilen = {"modell": [kz(1.02), kz(1.048), kz(1.02)], "kritiker": [kz(1.06), kz(1.094), kz(1.06)]}
    k, _, text = ev.verdict_e1(zeilen)
    assert k == "unsicher" and "liegt auf allen 3 Zufalls-Seeds vorn" in text and "aber nicht auf allen" not in text
    zeilen = {"modell": [kz(1.02), kz(1.12), kz(1.02)], "kritiker": [kz(1.06), kz(1.2), kz(1.06)]}
    assert "erreicht 1,10 aber nicht auf allen" in ev.verdict_e1(zeilen)[2]


@pytest.mark.parametrize("budget", [256, 4000])
def test_e1_saettigung_modell_ist_auf_allen_seeds_vorn(budget):
    zeilen = D.kennzahlen_bei("saett", budget)
    assert all(zeilen["modell"][s]["q90"] < zeilen[n][s]["q90"] for n in zeilen if n != "modell" for s in range(3))
    assert "liegt auf allen 3 Zufalls-Seeds vorn" in ev.verdict_e1(zeilen)[2]


def test_e1_keines_nennt_gleichstand_und_den_seed():
    zeilen = {"modell": drei(None), "kritiker": drei(2.711), "suche": drei(2.711)}
    k, _, text = ev.verdict_e1(zeilen)
    assert k == "keines" and "Am nächsten kommen gleichauf Kritiker und Zufallssuche (q90 2,711)" in text and "Zufalls-Seed 1000" in text
    assert "gleichauf" not in ev.verdict_e1({"modell": drei(1.3), "suche": drei(1.4)})[2]
    k, _, text = ev.verdict_e1(D.kennzahlen_bei("grenze", 32000))
    assert k == "keines" and "1,10 erreicht Gradient (REINFORCE) auf Zufalls-Seed 2000 (q90 1,085)" in text


def test_e1_nennt_abweichende_rangfolge_im_median():
    zeilen = {"modell": drei(1.02, median=1.015), "kritiker": drei(1.08, median=1.001)}
    assert "Nach dem Median läge dagegen Kritiker vorn" in ev.verdict_e1(zeilen)[2]


# ------------------------------------------------------------------ E2

def test_e2_alle_teils_keines():
    k, ampel, text = ev.verdict_e2({"modell": [8, 8, 8], "kritiker": [64, 64, 64]})
    assert (k, ampel) == ("alle", "success") and "Modell ab höchstens 8" in text and "schwanken" not in text
    k, ampel, text = ev.verdict_e2({"modell": [None, None, None], "kritiker": [64, 128, 64]})
    assert (k, ampel) == ("teils", "info") and "Nie bis 64 000: Modell" in text and "schwanken" in text
    assert ev.verdict_e2({"modell": [None] * 3, "kritiker": [None] * 3})[:2] == ("keines", "error")


# ------------------------------------------------------------------ E3

def test_e3_kippt_bleibt_gleiche_lage():
    a = {"modell": [8] * 3, "kritiker": [64] * 3}
    b = {"modell": [1000] * 3, "kritiker": [128] * 3}
    assert ev.verdict_e3(a, b, "grund", "saett")[:2] == ("kippt", "warning")
    assert ev.verdict_e3(a, a, "grund", "zwei")[0] == "bleibt"
    assert ev.verdict_e3(a, a, "grund", "grund")[0] == "gleiche_lage"


def test_e3_nur_auf_einem_seed_und_keines_in_b():
    a = {"modell": [8, 8, 8], "kritiker": [64, 64, 64]}
    b = {"modell": [1000, 32, 32], "kritiker": [128, 128, 128]}
    assert ev.verdict_e3(a, b, "grund", "saett")[0] == "unsicher"
    leer = {"modell": [None] * 3, "kritiker": [None] * 3}
    assert ev.verdict_e3(a, leer, "grund", "grenze")[0] == "keines"


def test_e3_lage_a_ohne_reihenfolge_ist_nicht_bleibt():
    leer = {"modell": [None] * 3, "kritiker": [None] * 3}
    voll = {"modell": [8, 8, 8], "kritiker": [64, 64, 64]}
    k, ampel, text = ev.verdict_e3(leer, voll, "grenze", "grund")
    assert (k, ampel) == ("keines", "error") and "In „Grenze 0,2“" in text
    for andere in C.LAGEN:
        if andere != "grenze":
            assert ev.verdict_e3(D.schwellen_hauptverfahren("grenze"), D.schwellen_hauptverfahren(andere), "grenze", andere)[0] == "keines"


def test_vertauscht_zaehlt_nie_als_unendlich():
    assert ev.vertauscht({"x": 8, "y": None}, {"x": None, "y": 64}) == [("x", "y")]


# ------------------------------------------------------------------ E4

def test_e4_fragen():
    assert ev.lage_zu_fragen("ja", "ja", "nein") == "grund" and ev.lage_zu_fragen("nein", "ja", "nein") == "saett"
    assert ev.lage_zu_fragen("ja", "nein", "nein") == "start0" and ev.lage_zu_fragen("ja", "ja", "ja") == "grenze"
    for komb in (("nein", "nein", "nein"), ("nein", "ja", "ja"), ("ja", "nein", "ja"), ("nein", "nein", "ja")):
        assert ev.lage_zu_fragen(*komb) is None
    assert ev.verdict_e4(None, None)[0] == "nicht_gemessen"


def test_e4_empfehlung():
    k, ampel, text = ev.verdict_e4("grund", {"modell": [8, 8, 8], "kritiker": [64, 64, 64], "suche": [None] * 3})
    assert (k, ampel) == ("eines", "success") and "Modell, dann rechnen" in text and "Modell schätzen, dann rechnen" in text
    assert ev.verdict_e4("grenze", {"modell": [None] * 3})[0] == "keine"
    assert ev.verdict_e4("grund", {"modell": [8, None, 8], "kritiker": [64, 64, 64]})[0] == "unsicher"
    k, _, text = ev.verdict_e4("grund", {"modell": [64, 64, 64], "kritiker": [64, 64, 64]})
    assert k == "mehrere" and "Modell und Kritiker" in text
