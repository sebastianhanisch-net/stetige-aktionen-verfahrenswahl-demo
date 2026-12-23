"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; je Preset die erwarteten Verdikte."""

import pytest

import sav_constants as C
import sav_daten as D
import sav_evaluation as ev
import sav_presets as P

# Erwartete Verdikt-Kategorien je Preset: (Experiment 1, Experiment 2, Experiment 3, Experiment 4)
ERWARTET: dict = {
    "Grundfall: 1 000 Schritte": ("gleich", "alle", "kippt", "eines"),
    "4 Wagen: 32 Gewichte": ("gleich", "alle", "bleibt", "eines"),
    "Start mit K = 0": ("vorn", "teils", "kippt", "eines"),
    "Enge Stellgrenze 0,2": ("keines", "keines", "keines", "keine"),
    "Sättigender Antrieb": ("gleich", "teils", "kippt", "eines"),
    "Große Störung s = 1": ("gleich", "alle", "bleibt", "eines"),
}


def test_jedes_preset_hat_hilfe_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP) == set(ERWARTET)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.SETTING_SPECS), name
        for key, wert in preset.items():
            spec = P.SETTING_SPECS[key]
            assert spec.werte is None or wert in spec.werte, (name, key)


def test_standard_preset_ist_der_standard():
    erstes = next(iter(C.PRESETS))
    assert C.PRESETS[erstes] == {}
    assert P.preset_werte(erstes) == C.DEFAULTS


def test_einstellungen_haben_standardwerte_in_den_grenzen():
    for key, spec in P.SETTING_SPECS.items():
        if spec.werte is not None:
            assert spec.default in spec.werte, key
        else:
            assert spec.lo <= spec.default <= spec.hi, key


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_erwartete_verdikte_je_preset(name):
    w = P.preset_werte(name)
    lage_q = ev.lage_zu_fragen(w["form"], w["start"], w["eng"])
    ist = (
        ev.verdict_e1(D.kennzahlen_bei(w["lage"], w["budget"]))[0],
        ev.verdict_e2(D.schwellen(w["lage"]))[0],
        ev.verdict_e3(D.schwellen_hauptverfahren(w["lage_a"]), D.schwellen_hauptverfahren(w["lage_b"]), w["lage_a"], w["lage_b"])[0],
        ev.verdict_e4(lage_q, D.schwellen(lage_q) if lage_q else None)[0],
    )
    assert ist == ERWARTET[name]
