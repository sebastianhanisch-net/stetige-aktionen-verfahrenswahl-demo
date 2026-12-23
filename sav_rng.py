"""Zufall: zählerbasiertes, vektorisiertes SplitMix64 mit bitgleichen Normalwerten.

Der i-te Wert hängt nur von (Zufalls-Seed, Strom, Lauf, Zähler) ab, nicht von der Reihenfolge oder Stapelung der Abrufe. Verwendet werden nur
ganzzahlige Operationen und die nach IEEE 754 korrekt gerundeten Grundrechenarten samt Wurzel; auch der Logarithmus ist selbst gerechnet. Damit
sind die Werte auf jeder Plattform gleich (keine libm-Funktion, kein BLAS).

Zähler-Aufbau: Strom (16 Bit) | Lauf (16 Bit) | Zähler (32 Bit). Jeder Zweck hat seinen eigenen Strom, damit eine Änderung an einem Verfahren
die Würfe der anderen nicht verschiebt. Kopie-Konvention: Datei wortgleich als `<präfix>_rng.py` in die Demo kopieren."""

import numpy as np

MASK = (1 << 64) - 1
_G = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11, _S32 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11), np.uint64(32)

# Ströme (jeder Zweck eigener Strom)
STROM_START = 1        # Startzustände
STROM_STOERUNG = 2     # Störung der Strecke
STROM_POLITIK = 3      # Würfeln der Aktion (Gauß-Politik, Erkundungsrauschen)
STROM_ERKUNDEN = 4     # ε-Münze bei gestuften Aktionen
STROM_AKTION = 5       # gleichverteilte Zufallsaktion
STROM_SUCHE = 6        # Änderungen der Gewichte bei Suche ohne Gradient
STROM_STAPEL = 7       # Ziehen aus dem Speicher (Replay)
STROM_GEWICHTE = 8     # Startgewichte

REFERENZ_SEED0 = (0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F)


def splitmix_u64(seed: int, idx) -> np.ndarray:
    """Wert Nummer idx (ab 0) der SplitMix64-Folge mit Startwert `seed`; idx ganzzahliges Array oder Skalar."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + (np.asarray(idx, dtype=np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def index(strom: int, lauf, zaehler) -> np.ndarray:
    """Zusammengesetzter Zähler: Strom (unter 2^16), Lauf (unter 2^16), Zähler (unter 2^32); vektorisiert."""
    return ((np.uint64(strom) << np.uint64(48)) | (np.asarray(lauf, dtype=np.uint64) << _S32)
            | np.asarray(zaehler, dtype=np.uint64))


def roh(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    return splitmix_u64(seed, index(strom, lauf, zaehler))


def uniform(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    """Gleichverteilt in [0, 1) mit 53 Bit."""
    return (roh(seed, strom, lauf, zaehler) >> _S11).astype(np.float64) * (1.0 / float(1 << 53))


def ganzzahl(seed: int, strom: int, lauf, zaehler, n: int) -> np.ndarray:
    """Ganzzahl in 0..n-1 (n < 2^31), rein ganzzahlig."""
    z = roh(seed, strom, lauf, zaehler)
    return (((z >> _S32) * np.uint64(n)) >> _S32).astype(np.int64)


_LN2 = 0.6931471805599453
_WURZEL2 = 1.4142135623730951


def ln(x) -> np.ndarray:
    """Natürlicher Logarithmus für x > 0 aus Grundrechenarten: x = m * 2^e mit m in [1/√2, √2), ln m = 2 atanh((m-1)/(m+1))."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    klein = m < _WURZEL2 / 2.0
    m = np.where(klein, m * 2.0, m)
    e = np.where(klein, e - 1, e).astype(np.float64)
    t = (m - 1.0) / (m + 1.0)
    t2 = t * t
    s = 1.0 / 21.0
    for k in (19, 17, 15, 13, 11, 9, 7, 5, 3, 1):
        s = s * t2 + 1.0 / k
    return e * _LN2 + 2.0 * t * s


# Acklams rationale Näherung der Umkehrfunktion der Normalverteilung (relativer Fehler unter 1,2e-9)
_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
_P_RAND = 0.02425


def _poly(koeff, x):
    s = koeff[0]
    for k in koeff[1:]:
        s = s * x + k
    return s


def normal_aus_uniform(p) -> np.ndarray:
    """Standardnormale Quantile zu p in (0, 1)."""
    p = np.asarray(p, dtype=np.float64)
    q = p - 0.5
    r = q * q
    mitte = _poly(_A, r) * q / (_poly(_B, r) * r + 1.0)
    pr = np.minimum(p, 1.0 - p)
    t = np.sqrt(-2.0 * ln(np.maximum(pr, 1e-300)))
    rand = _poly(_C, t) / (_poly(_D, t) * t + 1.0)          # negativ (unteres Ende)
    rand = np.where(p < 0.5, rand, -rand)
    return np.where(pr < _P_RAND, rand, mitte)


def normal(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    """Standardnormalverteilt; u = (k + 1/2) / 2^52 liegt nie auf 0 oder 1."""
    k = (roh(seed, strom, lauf, zaehler) >> np.uint64(12)).astype(np.float64)
    return normal_aus_uniform((k + 0.5) * (1.0 / float(1 << 52)))
