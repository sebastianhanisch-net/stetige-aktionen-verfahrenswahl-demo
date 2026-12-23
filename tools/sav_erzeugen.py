"""Erzeugt `sav_daten.json`: Abstimmung und Messung aller Verfahren in allen Lagen.

Aufruf (im Demo-Ordner):
    python tools/sav_erzeugen.py                       # alles, was noch fehlt (je Lage und Verfahren wird sofort gespeichert)
    python tools/sav_erzeugen.py --teil grund zwei     # nur diese Lagen
    python tools/sav_erzeugen.py --teil grund --neu    # diese Lage neu rechnen
    python tools/sav_erzeugen.py --check               # Messungen mit den gespeicherten Einstellungen nachrechnen und vergleichen
    python tools/sav_erzeugen.py --check --voll        # auch die Abstimmung wiederholen (dauert so lange wie das Erzeugen)
    python tools/sav_erzeugen.py --teil jstern         # die beiden simulierten Vergleichswerte J* ausgeben

Ein Rechenprozess, ein Thread. Die Beschleunigung in `sav_schnell.py` ändert keine Zahl (in den Tests geprüft)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import sav_constants as C  # noqa: E402
import sav_lagen as L  # noqa: E402
import sav_messung as M  # noqa: E402
import sav_schnell  # noqa: E402
import sav_sim  # noqa: E402
import sav_welt as w  # noqa: E402

DATEI = ROOT / "sav_daten.json"
TOLERANZ = 1e-3                     # relativ; die Verfahren mit linearer Algebra hängen am Rechner


def laden() -> dict:
    return json.loads(DATEI.read_text(encoding="utf-8")) if DATEI.exists() else {"lagen": {}, "sekunden": {}}


def speichern(daten: dict) -> None:
    tmp = DATEI.with_suffix(".tmp")
    tmp.write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, DATEI)


def jstern() -> dict:
    """Die beiden Vergleichswerte ohne Formel: beste Gitterregel unter der Stellgrenze, beste lineare Regel bei Sättigung."""
    grenze = w.vergleichswert_grenze(w.wagen(u_max=C.GRENZE_UMAX))
    strecke = w.wagen()
    K = sav_sim.beste_lineare(strecke, C.SAETTIGUNG_C, w.riccati(strecke)[1])
    saett = float(sav_sim.kosten_viele(strecke, K[None, ...], C.SAETTIGUNG_C, **C.MESS_SIM)[0])
    return {"grenze": float(grenze), "saett": saett, "saett_K": [float(x) for x in K.ravel()]}


def _gleich(a, b, pfad: str, fehler: list) -> int:
    """Zahl der verglichenen Werte; Abweichungen wandern in `fehler`."""
    if isinstance(a, dict):
        return sum(_gleich(a[k], b.get(k), f"{pfad}.{k}", fehler) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            fehler.append(f"{pfad}: Länge {len(a)} statt {len(b)}")
            return 1
        return sum(_gleich(x, y, f"{pfad}[{i}]", fehler) for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, float) and isinstance(b, (int, float)):
        if abs(a - b) > TOLERANZ * max(1.0, abs(a)):
            fehler.append(f"{pfad}: gespeichert {a}, nachgerechnet {b}")
    elif a != b:
        fehler.append(f"{pfad}: gespeichert {a!r}, nachgerechnet {b!r}")
    return 1


def nachmessen(lage: str, verfahren: str, zeilen: dict) -> dict:
    """Messungen mit den gespeicherten Einstellungen (ohne Abstimmung)."""
    neu: dict = {}
    for feld_cfg, feld, seeds in (("cfg", "mess", C.SEEDS_MESSEN), ("cfg_q90", "mess_q90", (C.SEED_ANZEIGE,))):
        gruppen: dict = {}
        for b, z in zeilen.items():
            gruppen.setdefault(json.dumps(z[feld_cfg], sort_keys=True), []).append(int(b))
        for cfg, bs in gruppen.items():
            je_seed = [M.messen(lage, verfahren, json.loads(cfg), sorted(bs), seed) for seed in seeds]
            for b in bs:
                eintrag = neu.setdefault(str(b), {})
                if feld == "mess":
                    eintrag[feld] = [M.kz(x[b]) for x in je_seed]
                    eintrag["werte"] = [round(float(x), 5) if x != float("inf") else None for x in je_seed[0][b]]
                else:
                    eintrag[feld] = M.kz(je_seed[0][b])
    return neu


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teil", nargs="*", default=None, help="Lagen (oder jstern)")
    ap.add_argument("--neu", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--voll", action="store_true", help="mit --check: auch die Abstimmung wiederholen")
    arg = ap.parse_args()
    sav_schnell.aktiviere()
    melde = lambda text: print(f"    {time.strftime('%H:%M:%S')} {text}", flush=True)

    teile = arg.teil if arg.teil else list(C.LAGEN)
    fehler: list = []
    n = 0
    if "jstern" in teile:
        j = jstern()
        print(json.dumps(j), flush=True)
        n += _gleich({"grenze": C.J_STERN_GRENZE, "saett": C.J_STERN_SAETT}, {"grenze": j["grenze"], "saett": j["saett"]}, "jstern", fehler)
        teile = [t for t in teile if t != "jstern"]
    daten = laden()
    for lage in teile:
        for verfahren in L.verfahren_liste(lage):
            alt = daten["lagen"].get(lage, {}).get(verfahren)
            t0 = time.time()
            if arg.check:
                if alt is None:
                    fehler.append(f"{lage}.{verfahren}: fehlt in sav_daten.json")
                    n += 1
                    continue
                neu = M.abstimmen_und_messen(lage, verfahren, melde=melde) if arg.voll else nachmessen(lage, verfahren, alt)
                soll = {b: {k: z[k] for k in neu[b]} for b, z in alt.items()}
                n += _gleich(soll, neu, f"{lage}.{verfahren}", fehler)
                print(f"geprüft {lage} {verfahren} ({time.time() - t0:.0f} s)", flush=True)
            else:
                if alt is not None and not arg.neu:
                    continue
                print(f"{lage} {verfahren} ...", flush=True)
                ergebnis = M.abstimmen_und_messen(lage, verfahren, melde=melde)
                daten = laden()
                daten["lagen"].setdefault(lage, {})[verfahren] = ergebnis
                daten["sekunden"][f"{lage}.{verfahren}"] = round(time.time() - t0)
                speichern(daten)
                print(f"{lage} {verfahren} fertig in {time.time() - t0:.0f} s", flush=True)
    for f in fehler[:40]:
        print("ABWEICHUNG", f)
    if arg.check or n:
        print(f"GESAMT: {n} Prüfungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    raise SystemExit(main())
