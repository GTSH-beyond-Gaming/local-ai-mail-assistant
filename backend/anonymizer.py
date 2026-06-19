"""
Selbstgebaute, reversible Anonymisierung - rein lokal, keine Fremd-Bibliothek,
keine Kosten, deterministisch (gleicher Input -> gleicher Output).

Erkennt personenbezogene Daten per Regex + Heuristik, ersetzt sie durch
KONSISTENTE Platzhalter ([NAME_1], [EMAIL_1], ...) und kann sie verlustfrei
wieder einsetzen. Gleiche Entitaet -> gleicher Platzhalter.

Rollen: Namen aus der ANREDE gelten als Empfaenger (der Nutzer selbst),
Namen aus der GRUSSFORMEL als Absender (die in der Antwort anzusprechende Person).
Diese Rolleninfo (Feld `sender`) braucht der Endpunkt, damit der Entwurf den
Absender anspricht und nicht den Empfaenger.

Bewusst NUR Standardbibliothek (re, dataclasses), damit wir unabhaengig bleiben.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- Namens-Bausteine ---
_NAME = r"((?:Dr\.\s+|Prof\.\s+)?[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+){0,2})"

# Woerter, die NACH einer Anrede/Gruss-Phrase KEIN Personenname sind (Fehl-Treffer-Schutz)
_NAME_STOP = {
    "Damen", "Herren", "Herr", "Frau", "Team", "Kundenservice", "Kundendienst",
    "Support", "Service", "Ihr", "Ihre", "Euer", "Wir", "Sie", "Mit", "Viele",
    "Beste", "Herzliche", "Freundliche", "Liebe", "Lieber", "Sehr", "Hallo", "Guten",
    "Per", "Betreff", "Anbei", "Vielen", "Danke", "Gerne", "Respektvolle", "Respektvollen",
}

# Anrede -> Empfaenger. "Herr/Frau" optional und NICHT mitmaskiert (group 1 = nur der Name).
_SALUTATION_NAME = re.compile(
    r"(?i:sehr\s+geehrte[r]?|liebe[r]?|hallo|guten\s+(?:tag|morgen|abend))"
    r"\s+(?:(?i:herr|frau)\s+)?" + _NAME
)

# Grussformel umlaut-/ss-tolerant: Gruß / Gruss / Grüße / Grüssen / Gruessen / MfG / LG ...
_GRUSS = r"gr(?:ü|ue|u)(?:ß|ss)(?:e[n]?)?"
_GREETING_RE = re.compile(
    r"(?i:mit\s+freundlichen\s+" + _GRUSS +
    r"|(?:viele|beste|herzliche|liebe|freundliche|respektvolle[n]?|mit\s+besten)\s+" + _GRUSS +
    r"|" + _GRUSS + r"|mfg|lg)"
)

# Eine Zeile (oder ein Zeilenrest), die NUR aus optional Titel/Anrede + 1-3 Namensteilen besteht.
_NAME_LINE_RE = re.compile(
    r"^\s*(?:(?:Dr|Prof)\.?\s+)?(?:(?i:herr|frau)\s+)?"
    r"(?P<name>[A-ZÄÖÜ][a-zäöüß]+(?:[ \-][A-ZÄÖÜ][a-zäöüß]+){0,2})\s*$"
)

# --- Strukturierte Muster (Reihenfolge zaehlt: spezifisch vor generisch) ---
_PATTERNS = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?\d){10,30}\b")),
    ("ZIP_CITY", re.compile(r"\b\d{5}\s+[A-ZÄÖÜ][a-zäöüß]+(?:[ -][A-ZÄÖÜ][a-zäöüß]+)*")),
    ("STREET", re.compile(
        # 'stra(ße|sse)' deckt beide Schreibweisen ab - 'Strasse' ohne ss-Ligatur ist sehr haeufig
        r"\b[A-ZÄÖÜ][a-zäöüß.\-]+(?:stra(?:ße|sse)|str\.|weg|allee|platz|gasse|ring|damm)\s+\d+[a-z]?\b"
    )),
    ("PHONE", re.compile(r"(?<!\w)(?:\+49|0049|0)[\d /().\-]{5,}\d")),
]


@dataclass
class AnonResult:
    masked: str
    mapping: dict = field(default_factory=dict)        # placeholder -> original
    entities: list = field(default_factory=list)       # [{type, original, placeholder, role?}]
    sender: str | None = None                          # Platzhalter des Absenders (Gruss) -> ansprechen
    recipients: list = field(default_factory=list)     # Platzhalter der Empfaenger (Anrede)


def _clean_name(cand: str) -> str | None:
    cand = (cand or "").strip()
    if not cand:
        return None
    if cand.split()[0] in _NAME_STOP:
        return None
    return cand


def _find_salutation_names(text: str) -> list[str]:
    """Namen aus der Anrede = Empfaenger (der Nutzer)."""
    out: list[str] = []
    for m in _SALUTATION_NAME.finditer(text):
        nm = _clean_name(m.group(1))
        if nm and nm not in out:
            out.append(nm)
    return out


def _find_closing_names(text: str) -> list[str]:
    """Name(n) aus der Grussformel/Signatur = Absender. Robust gegen Smileys,
    Zusatzzeilen (Funktion/Firma) und einzeilige wie mehrzeilige Schreibweise."""
    lines = text.splitlines()
    greet_idx = -1
    for i, ln in enumerate(lines):
        if _GREETING_RE.search(ln):
            greet_idx = i  # letzte Grussformel = Signatur am Ende
    if greet_idx < 0:
        return []

    # Variante A: Name direkt hinter der Grussformel auf derselben Zeile ("Viele Gruesse, Lisa Krause")
    gline = lines[greet_idx]
    m = _GREETING_RE.search(gline)
    rest = gline[m.end():] if m else ""
    rest = re.sub(r"^[\s,;:!.()\-=^_*~]+", "", rest).strip()  # fuehrende Satzzeichen/Smileys weg
    if rest:
        mm = _NAME_LINE_RE.match(rest)
        if mm:
            nm = _clean_name(mm.group("name"))
            if nm:
                return [nm]

    # Variante B: erste namensartige Zeile NACH der Grussformel (Smiley-/Leerzeilen ueberspringen)
    for ln in lines[greet_idx + 1: greet_idx + 6]:
        if not ln.strip():
            continue
        mm = _NAME_LINE_RE.match(ln)
        if mm:
            nm = _clean_name(mm.group("name"))
            if nm:
                return [nm]
    return []


def anonymize(text: str, seed: "AnonResult | None" = None) -> AnonResult:
    """Maskiert PII. Mit `seed` werden Platzhalter eines frueheren Laufs
    konsistent weiterverwendet (z.B. Mail + Entwurf im selben /refine-Vorgang)."""
    if seed is not None:
        mapping: dict[str, str] = dict(seed.mapping)
        rev: dict[str, str] = {orig: ph for ph, orig in seed.mapping.items()}
        counters: dict[str, int] = {}
        for ph in mapping:
            mm = re.match(r"\[([A-Z_]+)_(\d+)\]", ph)
            if mm:
                counters[mm.group(1)] = max(counters.get(mm.group(1), 0), int(mm.group(2)))
        entities: list[dict] = list(seed.entities)
    else:
        mapping, rev, counters, entities = {}, {}, {}, []

    def placeholder_for(label: str, original: str) -> str:
        if original in rev:
            return rev[original]
        counters[label] = counters.get(label, 0) + 1
        ph = f"[{label}_{counters[label]}]"
        rev[original] = ph
        mapping[ph] = original
        entities.append({"type": label, "original": original, "placeholder": ph})
        return ph

    recipient_names = _find_salutation_names(text)
    sender_names = _find_closing_names(text)

    # 1) Namen ersetzen (laengste zuerst, damit Teilnamen nicht zerstueckeln)
    name_to_ph: dict[str, str] = {}
    for name in sorted(set(recipient_names + sender_names), key=len, reverse=True):
        ph = placeholder_for("NAME", name)
        name_to_ph[name] = ph
        text = text.replace(name, ph)

    sender_ph = next((name_to_ph[n] for n in sender_names if n in name_to_ph), None)
    recipient_phs = [name_to_ph[n] for n in recipient_names if n in name_to_ph]

    # Rolle in den Entities vermerken (fuer Transparenz in der GUI)
    for e in entities:
        if e["placeholder"] == sender_ph:
            e["role"] = "absender"
        elif e["placeholder"] in recipient_phs:
            e["role"] = "empfaenger"

    # 2) Strukturierte Muster
    for label, rx in _PATTERNS:
        text = rx.sub(lambda m, lbl=label: placeholder_for(lbl, m.group(0)), text)

    return AnonResult(masked=text, mapping=mapping, entities=entities,
                      sender=sender_ph, recipients=recipient_phs)


def deanonymize(text: str, mapping: dict[str, str]) -> str:
    # Laengste Platzhalter zuerst, damit [NAME_10] nicht von [NAME_1] zerlegt wird
    for ph in sorted(mapping, key=len, reverse=True):
        text = text.replace(ph, mapping[ph])
    return text


if __name__ == "__main__":
    sample = (
        "Hallo Herr Mustermann,\n\n"
        "ich melde mich wegen Ihres Profils.\n\n"
        "Mit respektvollen Grüßen :)\n\n"
        "Erika Beispiel\n"
        "Projektbetreuerin"
    )
    res = anonymize(sample)
    print("=== MASKIERT (das sieht das LLM) ===")
    print(res.masked)
    print("\nsender =", res.sender, "| recipients =", res.recipients)
    for e in res.entities:
        print(f"  {e['placeholder']:<10} <- {e['type']:<6} {e.get('role','-'):<11} {e['original']!r}")
    print("\nRound-Trip verlustfrei?", deanonymize(res.masked, res.mapping) == sample)
