"""Die Tabellen der README aus `sav_daten.json` (der Test `tests/test_claims.py` vergleicht sie mit der README).

Aufruf: python tools/sav_tabellen.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sav_constants as C  # noqa: E402
import sav_daten as D  # noqa: E402
import sav_evaluation as ev  # noqa: E402
import sav_lagen as L  # noqa: E402

SPALTEN = C.VERFAHREN + ("kritiker_gekappt",)


def _kopf(erste: str, spalten) -> list:
    namen = ["Modell", "Kritiker", "Gradient", "Zufallssuche", "Kritiker gekappt"]
    namen = dict(zip(SPALTEN, namen))
    return ["| " + " | ".join([erste] + [namen[v] for v in spalten]) + " |", "|" + "---|" * (len(spalten) + 1)]


def _zelle_schwelle(s: list) -> str:
    erst = ev.schritte_text(s[0]).replace(" bis 64 000", "")
    andere = [ev.schritte_text(x).replace(" bis 64 000", "") for x in s[1:]]
    return erst if all(a == erst for a in andere) else f"{erst} ({' / '.join(andere)})"


def tabelle_schwellen() -> str:
    zeilen = _kopf("Lage", SPALTEN)
    for lage in C.LAGEN:
        s = D.schwellen(lage)
        zeilen.append("| " + " | ".join([C.LAGE_KURZ[lage]] + [_zelle_schwelle(s[v]) if v in s else "–" for v in SPALTEN]) + " |")
    return "\n".join(zeilen)


def tabelle_budget(budget: int) -> str:
    """Je Lage und Verfahren: Median / q90 / Anteil weggelaufen auf Zufalls-Seed 1000."""
    zeilen = _kopf("Lage", SPALTEN)
    for lage in C.LAGEN:
        kz = D.kennzahlen_bei(lage, budget)
        zellen = []
        for v in SPALTEN:
            if v not in kz:
                zellen.append("–")
                continue
            z = kz[v][0]
            zellen.append(f"{ev.jj(z['median'])} / {ev.jj(z['q90'])} / {ev.anteil(z['instabil'])}")
        zeilen.append("| " + " | ".join([C.LAGE_KURZ[lage]] + zellen) + " |")
    return "\n".join(zeilen)


def schwellen_q90_wahl(lage: str) -> dict:
    """Schwellen auf Zufalls-Seed 1000, wenn die Einstellung nach q90 statt nach dem Median gewählt wird."""
    out = {}
    for v in L.verfahren_liste(lage):
        q90 = {int(b): z["mess_q90"]["q90"] for b, z in D.zeilen(lage, v).items()}
        out[v] = ev.erste_schwelle(q90)
    return out


def tabelle_wahlregel() -> str:
    """Nur die Zellen, in denen sich die Schwelle (Seed 1000) mit der Wahlregel ändert."""
    zeilen = ["| Lage | Verfahren | Wahl nach Median | Wahl nach q90 |", "|---|---|---|---|"]
    for lage in C.LAGEN:
        median, q90 = D.schwellen(lage), schwellen_q90_wahl(lage)
        for v in L.verfahren_liste(lage):
            if median[v][0] != q90[v]:
                name = dict(zip(SPALTEN, ("Modell", "Kritiker", "Gradient", "Zufallssuche", "Kritiker gekappt")))[v]
                zeilen.append(f"| {C.LAGE_KURZ[lage]} | {name} | {ev.schritte_text(median[v][0])} | {ev.schritte_text(q90[v])} |")
    return "\n".join(zeilen)


if __name__ == "__main__":
    print(tabelle_schwellen())
    print()
    for b in (256, 1000, 16000):
        print(f"Budget {b}")
        print(tabelle_budget(b))
        print()
    print(tabelle_wahlregel())
