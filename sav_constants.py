"""Feste Annahmen: Lagen, Messplan, Abstimmgitter, Reglerstufen, Presets und Farben."""

# ---------------------------------------------------------------- Messung
SEED_ABSTIMMEN = 500
SEEDS_MESSEN = (1000, 2000, 3000)          # angezeigt wird der erste, die anderen prüfen, ob der Befund hält
SEED_ANZEIGE = SEEDS_MESSEN[0]
LAEUFE_ABSTIMMEN = 16
LAEUFE_MESSEN = 32
SCHWELLE = 1.10                            # q90 von J/J* höchstens so groß
GLEICH_BIS = 1.02                          # beide besten höchstens hier: „gleichauf“
WEG_AB = 100.0                             # nur mit Stellgrenze oder Sättigung: simulierte Kosten über dem WEG_AB-Fachen von J* zählen als weggelaufen
BUDGETS = (8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000)

# ---------------------------------------------------------------- Abstimmgitter (für alle Lagen dasselbe, siehe README)
EPISODENLAENGEN = (10, 20, 50)
REINFORCE_SIGMA = (0.1, 0.3, 1.0)
REINFORCE_ARTEN = (("norm", 0.01), ("norm", 0.03), ("norm", 0.1), ("natur", 0.003), ("natur", 0.01), ("natur", 0.03))
REINFORCE_E = 4
REINFORCE_DMAX = 0.1                       # Kappung der Schrittlänge beim „natürlichen“ Schritt
KRITIKER_SIGMA = (0.1, 0.3, 1.0, 2.0)
KRITIKER_JEDE = (10, 50, 200)
KRITIKER_JEDE_VIER = (20, 100, 500)                    # vier Wagen: 78 Unbekannte, deshalb größere Abstände
KRITIKER_EPISODEN = (10, 50)
KRITIKER_ABSTIMMEN_BIS = 16000      # Kritiker-Fassungen: darüber gilt die bei 16 000 Schritten gewählte Einstellung (spart Rechenzeit)
MODELL_SIGMA = (0.1, 0.3, 1.0, 2.0)
SUCHE_ALPHA = (0.003, 0.01, 0.03, 0.1, 0.3)
SUCHE_NU = (0.1, 0.3, 1.0)
SUCHE_NB = ((2, 2), (8, 4), (32, 16))

# Gitter der gekappten Kritiker-Fassung (Stellgrenze): sie durchläuft bei jeder Verbesserung den ganzen Speicher, deshalb
# kurze Abstände nur für kleine Schrittzahlen.
GEKAPPT_JEDE_KLEIN = (10, 20, 50, 200)     # bis GEKAPPT_KLEIN Schritte
GEKAPPT_JEDE_GROSS = (200, 1000, 4000)     # bis zum Ende
GEKAPPT_KLEIN = 4000
GEKAPPT_SIGMA = (0.1, 0.3, 1.0, 2.0)

# ---------------------------------------------------------------- Lagen
STRECKE_S = 0.2
STOERUNG_GROSS = 1.0
GRENZE_UMAX = 0.2
SAETTIGUNG_C = 1.0                         # der Antrieb wirkt als u / wurzel(1 + (u/c)^2)
STARTFAKTOR = 0.6

# Vergleichswerte J* der beiden Lagen ohne Formel (simuliert mit Zufalls-Seed 9001, 4 000 Läufe, 600 Schritte, Einlauf 100).
# Stellgrenze: beste gefundene Gitterregel; Sättigung: beste gefundene lineare Regel. `tools/sav_erzeugen.py --check --teil jstern` rechnet nach.
J_STERN_GRENZE = 0.8244
J_STERN_SAETT = 0.197861
K_BESTE_SAETT = ((0.42208244, 1.27157172),)  # beste gefundene lineare Regel bei Sättigung
MESS_SIM = dict(seed=9001, laeufe=4000, T=600, einlauf=100)
ABSTIMM_SIM = dict(seed=9001, laeufe=400, T=300, einlauf=100)

LAGEN = ("grund", "zwei", "vier", "start0", "grenze", "saett", "stoerung")
LAGE_NAMEN = {
    "grund": "Grundfall: 1 Wagen, 2 Gewichte",
    "zwei": "2 Wagen, 8 Gewichte",
    "vier": "4 Wagen, 32 Gewichte",
    "start0": "Start mit K = 0 (instabil)",
    "grenze": "Enge Stellgrenze |u| ≤ 0,2",
    "saett": "Sättigender Antrieb",
    "stoerung": "Große Störung s = 1",
}
LAGE_KURZ = {"grund": "Grundfall", "zwei": "2 Wagen", "vier": "4 Wagen", "start0": "Start K = 0", "grenze": "Grenze 0,2", "saett": "Sättigung",
             "stoerung": "Störung s = 1"}
LAGE_ERKLAERUNG = {
    "grund": "Ein Wagen (Ort und Geschwindigkeit, gesteuert wird die Beschleunigung), Störung s = 0,2, Start mit dem 0,6-Fachen der besten Regel.",
    "zwei": "Zwei getrennte Wagen; die Verfahren wissen das nicht und lernen 8 Gewichte.",
    "vier": "Vier getrennte Wagen; 32 Gewichte.",
    "start0": "Wie der Grundfall, aber die Startregel ist K = 0: sie stabilisiert den Wagen nicht.",
    "grenze": "Die Stellgröße wird bei ±0,2 abgeschnitten. Vergleichswert ist die beste gefundene Regel, die die Grenze kennt (simuliert).",
    "saett": "Die Stellgröße wirkt nur als u / √(1 + u²): große Befehle wirken immer schwächer. Vergleichswert ist die beste gefundene lineare Regel (simuliert).",
    "stoerung": "Wie der Grundfall, aber mit Störung s = 1 statt 0,2.",
}
LAGE_WAGEN = {"grund": 1, "zwei": 2, "vier": 4, "start0": 1, "grenze": 1, "saett": 1, "stoerung": 1}

VERFAHREN = ("modell", "kritiker", "reinforce", "suche")
VERFAHREN_NAMEN = {"modell": "Modell, dann rechnen", "kritiker": "Kritiker", "reinforce": "Gradient (REINFORCE)", "suche": "Zufallssuche",
                   "kritiker_gekappt": "Kritiker (Ziel gekappt)"}
VERFAHREN_KURZ = {"modell": "Modell", "kritiker": "Kritiker", "reinforce": "REINFORCE", "suche": "Suche", "kritiker_gekappt": "Kritiker gekappt"}
NACHBARDEMO = {"reinforce": "Die Zahl direkt lernen", "kritiker": "Ein Kritiker liefert die Richtung", "modell": "Modell schätzen, dann rechnen",
               "suche": "Reicht Probieren?", "kritiker_gekappt": "Ein Kritiker liefert die Richtung"}

# ---------------------------------------------------------------- Regler
BUDGET_STUFEN = BUDGETS
BEISPIEL_BUDGETS = (64, 256, 1000, 4000)    # live: ein Lauf je Verfahren
LIVE_SCHRITTE = 40                         # gezeigte Fahrt des Wagens
SEED_MAX = 999_999

DEFAULTS = {
    "lage": "grund", "budget": 1000, "bsp_budget": 1000, "seed": 1000, "kurve": "q90", "lage_a": "grund", "lage_b": "saett",
    "form": "ja", "start": "ja", "eng": "nein",
}

FARBE = {"suche": "#d1495b", "reinforce": "#2e86ab", "kritiker": "#3b7a57", "modell": "#7b5ea7", "kritiker_gekappt": "#c98a1a"}
FARBE_OPT = "#222222"
FARBE_GRAU = "#9a9a9a"

# ---------------------------------------------------------------- Presets (nur Abweichungen vom Standard)
PRESETS = {
    "Grundfall: 1 000 Schritte": {},
    "4 Wagen: 32 Gewichte": {"lage": "vier", "budget": 4000, "lage_b": "vier"},
    "Start mit K = 0": {"lage": "start0", "budget": 4000, "lage_b": "start0", "start": "nein"},
    "Enge Stellgrenze 0,2": {"lage": "grenze", "budget": 16000, "lage_b": "grenze", "eng": "ja"},
    "Sättigender Antrieb": {"lage": "saett", "budget": 16000, "lage_b": "saett", "form": "nein"},
    "Große Störung s = 1": {"lage": "stoerung", "budget": 1000, "lage_b": "stoerung"},
}
PRESET_HELP = {
    "Grundfall: 1 000 Schritte": "Ein Wagen, 1 000 Schritte: welches Verfahren liegt vorn?",
    "4 Wagen: 32 Gewichte": "Mehr Gewichte: wer fällt zurück?",
    "Start mit K = 0": "Die Startregel stabilisiert den Wagen nicht.",
    "Enge Stellgrenze 0,2": "Die Stellgröße ist eng begrenzt: hält eine Regel das Ziel?",
    "Sättigender Antrieb": "Die Strecke ist nicht linear, das Modell nimmt sie trotzdem linear an.",
    "Große Störung s = 1": "Fünffache Störung: mehr Zufall in den Daten.",
}
