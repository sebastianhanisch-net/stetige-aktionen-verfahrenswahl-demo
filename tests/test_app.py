"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import sav_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("state_key,wert", [("budget", C.BUDGETS[0]), ("budget", C.BUDGETS[-1]), ("bsp_budget", C.BEISPIEL_BUDGETS[0]),
                                            ("bsp_budget", C.BEISPIEL_BUDGETS[-1])])
def test_beide_stufenregler_an_den_enden(state_key, wert):
    at = _fresh_app()
    at.select_slider(key=state_key).set_value(wert).run(timeout=TIMEOUT)
    assert not at.exception, (state_key, wert, [str(e) for e in at.exception])


def test_seed_an_den_enden():
    for wert in (0, C.SEED_MAX):
        at = _fresh_app()
        at.number_input(key="seed").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception, (wert, [str(e) for e in at.exception])


@pytest.mark.parametrize("lage", C.LAGEN)
def test_jede_lage_in_allen_experimenten(lage):
    at = _fresh_app()
    at.selectbox(key="lage").set_value(lage)
    at.selectbox(key="lage_a").set_value(lage)
    at.selectbox(key="lage_b").set_value("grund")
    at.run(timeout=TIMEOUT)
    assert not at.exception, (lage, [str(e) for e in at.exception])


def test_jede_antwortkombination_der_fragen():
    at = _fresh_app()
    for form in ("ja", "nein"):
        for start in ("ja", "nein"):
            for eng in ("ja", "nein"):
                at.radio(key="form").set_value(form)
                at.radio(key="start").set_value(start)
                at.radio(key="eng").set_value(eng)
                at.run(timeout=TIMEOUT)
                assert not at.exception, (form, start, eng, [str(e) for e in at.exception])


def test_permalink_setzt_die_regler_und_unsinn_wird_ignoriert():
    at = AppTest.from_file(APP_PATH)
    at.query_params["lage"] = "saett"
    at.query_params["n"] = "900"
    at.query_params["b"] = "mars"
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert at.selectbox(key="lage").value == "saett" and at.select_slider(key="budget").value == 1000
    assert at.selectbox(key="lage_b").value == C.DEFAULTS["lage_b"]


def test_pdf_erst_auf_klick_und_dann_als_download():
    at = _fresh_app()
    assert not at.get("download_button")
    at.button(key="pdf_knopf").click().run(timeout=TIMEOUT)
    assert not at.exception and at.get("download_button")


def test_die_app_zeigt_vier_experimente_und_die_erklaerung():
    at = _fresh_app()
    titel = [s.value for s in at.subheader]
    assert sum(t.startswith("🔬 Experiment") for t in titel) == 4 and any("Annahmen enden" in t for t in titel)
    text = " ".join(m.value for m in at.markdown)
    for wort in ("stetige Aktion", "Regel", "Gewicht", "J/J"):
        assert wort in text
