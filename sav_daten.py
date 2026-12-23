"""Zugriff auf die vorgerechneten Messungen in `sav_daten.json` (Erzeuger: `tools/sav_erzeugen.py`)."""

import json
from functools import lru_cache
from pathlib import Path

import sav_constants as C
import sav_evaluation as ev
import sav_lagen as L

DATEI = Path(__file__).resolve().parent / "sav_daten.json"


@lru_cache(maxsize=1)
def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8"))


def zeilen(lage: str, verfahren: str) -> dict:
    """{str(budget): Eintrag} eines Verfahrens in einer Lage."""
    return laden()["lagen"][lage][verfahren]


def eintrag(lage: str, verfahren: str, budget: int) -> dict:
    return zeilen(lage, verfahren)[str(budget)]


def kennzahlen_bei(lage: str, budget: int, feld: str = "mess") -> dict:
    """{verfahren: [kz je Seed]} bei einem Budget."""
    return {v: eintrag(lage, v, budget)[feld] for v in L.verfahren_liste(lage)}


def schwellen(lage: str, feld: str = "mess") -> dict:
    """{verfahren: [Schwelle je Seed]} für q90 <= 1,10."""
    return {v: ev.schwellen_je_seed(zeilen(lage, v), C.SCHWELLE, feld) for v in L.verfahren_liste(lage)}


def schwellen_hauptverfahren(lage: str) -> dict:
    """Ohne die gekappte Zusatzzeile (für den Vergleich zweier Lagen)."""
    return {v: s for v, s in schwellen(lage).items() if v in C.VERFAHREN}
