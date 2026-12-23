"""PDF-Bericht der aktuellen Auswahl (fpdf2, Standardschrift). Erst auf Klick erzeugt."""

from fpdf import FPDF

# Zeichen, die die Standardschrift (Latin-1) nicht kennt
ERSATZ = {"→": "->", "≤": "<=", "≥": ">=", "²": "^2", "·": "*", "σ": "sigma", "−": "-", "–": "-", "„": '"', "“": '"', "×": "x", "…": "...",
          "√": "Wurzel", "\u202f": " "}


def latin1(text: str) -> str:
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def bericht(titel: str, zeilen: list, verdikte: list, hinweis: str) -> bytes:
    """`zeilen`: Liste (Bezeichnung, Wert); `verdikte`: Liste von Texten."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, latin1(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for name, wert in zeilen:
        pdf.multi_cell(0, 6, latin1(f"{name}: {wert}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for text in verdikte:
        pdf.multi_cell(0, 6, latin1(text.replace("**", "")), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, latin1(hinweis), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
