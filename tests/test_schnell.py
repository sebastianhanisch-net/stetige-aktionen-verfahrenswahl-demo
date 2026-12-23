"""Die Beschleunigung ändert keine Zahl: dieselben Verfahren mit und ohne `sav_schnell` sind bitgleich."""

import numpy as np
import pytest

import sav_beispiel as B
import sav_constants as C
import sav_lagen as L
import sav_rng as rng
import sav_saettigung
import sav_schnell

FAELLE = [
    ("grund", "reinforce", dict(sigma=np.repeat([0.3, 1.0], 3), alpha=np.repeat([0.01, 0.03], 3)[:, None, None], schritt="natur", basis="zeit", T=10, E=4, dmax=0.1)),
    ("zwei", "suche", dict(alpha=np.repeat([0.01, 0.1], 3)[:, None, None], nu=np.repeat([0.1, 0.3], 3)[:, None, None, None], N=2, b=2, T=10)),
    ("grund", "kritiker", dict(sigma_e=np.repeat([0.3, 1.0], 3), jede=20)),
    ("zwei", "modell", dict(sigma_e=np.repeat([0.3, 1.0], 3))),
    ("saett", "kritiker", dict(sigma_e=np.repeat([0.3, 1.0], 3), jede=50)),
    ("saett", "reinforce", dict(sigma=0.3, alpha=0.03, schritt="norm", T=20)),
    ("grenze", "kritiker", dict(sigma_e=1.0, jede=20)),
]


@pytest.mark.parametrize("lage,verfahren,cfg", FAELLE)
def test_beschleunigung_ist_bitgleich(lage, verfahren, cfg):
    laeufe = np.tile(np.arange(3), 2)
    lg = L.lage(lage)
    normal = L.lernen(lg, verfahren, [400, 1200], laeufe, C.SEED_ABSTIMMEN, cfg)
    sav_schnell.aktiviere()
    try:
        schnell = L.lernen(lg, verfahren, [400, 1200], laeufe, C.SEED_ABSTIMMEN, cfg)
    finally:
        sav_schnell.deaktiviere()
    for b in (400, 1200):
        assert np.array_equal(normal[b], schnell[b], equal_nan=True)


def test_beispiel_der_app_rechnet_wie_der_messkern():
    """Vier Wagen ist die teuerste Lage des Beispiels; der beschleunigte Lauf liefert dieselbe Regel."""
    lg = L.lage("vier")
    for verfahren in L.verfahren_liste("vier"):
        cfg = B.cfg_fuer("vier", verfahren, 256)
        direkt = L.lernen(lg, verfahren, [256], [0], 7, cfg)[256]
        assert np.array_equal(B.lauf("vier", verfahren, 256, 7).K, direkt[0], equal_nan=True)


def test_nach_dem_abschalten_sind_die_originale_da():
    original = (rng.normal, sav_saettigung.verfahren(C.SAETTIGUNG_C)._t_matrix)
    sav_schnell.aktiviere()
    sav_schnell.deaktiviere()
    assert (rng.normal, sav_saettigung.verfahren(C.SAETTIGUNG_C)._t_matrix) == original


def test_vorrat_liefert_dieselben_wuerfe_wie_einzelaufrufe():
    lauf = np.arange(5)
    sav_schnell.aktiviere()
    try:
        vorrat = [rng.normal(3, rng.STROM_STOERUNG, lauf, z) for z in (0, 1, 2047, 2048, 100_003)]
    finally:
        sav_schnell.deaktiviere()
    direkt = [rng.normal(3, rng.STROM_STOERUNG, lauf, z) for z in (0, 1, 2047, 2048, 100_003)]
    for a, b in zip(vorrat, direkt):
        assert np.array_equal(a, b)
