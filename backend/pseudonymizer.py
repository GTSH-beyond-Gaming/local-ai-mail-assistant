"""
pseudonymizer.py — Reversible Pseudonymisierung für einen lokalen Mail-Assistenten

Zweck
-----
Erkennt personenbezogene Daten (PII) in einem Eingabetext, ersetzt sie durch
stabile, *umkehrbare* Platzhalter (z. B. [NAME_1]) und liefert die Zuordnung
zurueck. Nach der Modell-Antwort werden die Platzhalter wieder in die
Originalwerte uebersetzt (de-pseudonymisieren), bevor ein Mensch prueft.

Wichtige Eigenschaften
----------------------
- Pseudonymisierung (Art. 4 Nr. 5 DSGVO), NICHT Anonymisierung: umkehrbar,
  Daten bleiben personenbezogen. Genau so wird es benannt.
- Mehrere Entitaetstypen: NAME, ORT, FIRMA (via NER) + EMAIL, TEL, IBAN,
  ADRESSE, PLZ_ORT, DATUM, URL und optional BETRAG (Regex, deps-frei).
- Stabil: gleiche Person -> gleicher Platzhalter (innerhalb eines Vorgangs).
- NER-Backend austauschbar: lokal via Ollama (kein externer Dienst), oder
  spaeter Presidio/spaCy. Ohne NER laeuft die Regex-Schicht trotzdem.
- Restrisiko-Scan: zweiter Durchgang, der *strukturierte* PII findet, die
  durchgerutscht ist (Zahlencluster, E-Mail-Reste, IBAN-Muster) — das
  Sicherheitsnetz, bevor irgendetwas in die Cloud geht.
- Blockliste (extra_terms): kuratierte Begriffe, die IMMER maskiert werden —
  die praktische Antwort auf NER-Luecken (z. B. bekannte Mandanten, Orte).
- Nur Python-Standardbibliothek. Laeuft offline auf jeder Maschine.

Ehrliche Grenze
---------------
NER erkennt Namen/Orte nie zu 100 %. Die Recall-Qualitaet haengt am NER-Modell.
Produktive Empfehlung: gutes NER (Presidio + spaCy de) + Blockliste +
menschliche Pruefung der Zuordnung. Der Restrisiko-Scan deckt verlaesslich
strukturierte PII ab, nicht jeden Eigennamen.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional


# ----------------------------------------------------------------------------- 
# Datentypen
# -----------------------------------------------------------------------------

@dataclass
class Span:
    """Ein erkanntes PII-Vorkommen im Originaltext."""
    start: int
    end: int
    label: str          # interne Kategorie, z. B. "NAME", "EMAIL"
    text: str
    source: str         # "regex" | "ner" | "blockliste"
    score: float = 1.0


@dataclass
class PseudoResult:
    masked_text: str                       # Text mit Platzhaltern (geht ans Modell)
    mapping: dict                          # token -> original (der "Tresor")
    entities: list                         # list[Span], was erkannt wurde
    residual_warnings: list                # Hinweise auf moegliche PII-Reste


# -----------------------------------------------------------------------------
# Regex-Schicht (praezise, deps-frei) — Reihenfolge = Prioritaet bei Ueberlappung
# -----------------------------------------------------------------------------

_MONTHS = ("Januar|Februar|M\u00e4rz|April|Mai|Juni|Juli|August|"
           "September|Oktober|November|Dezember")

# Jede Regel: (label, compiled_regex). Strukturierte/lange Treffer zuerst.
_REGEX_RULES: list = [
    # IBAN: getrennte 4er-Gruppen (mit Leerzeichen) ODER kompakt am Stueck.
    # Erzwungenes Leerzeichen zwischen Gruppen -> frisst kein nachfolgendes Wort ("... abgebucht").
    ("IBAN", re.compile(
        r"\b[A-Z]{2}\d{2}(?:[ ][A-Za-z0-9]{2,4})+\b"
        r"|\b[A-Z]{2}\d{2}[A-Za-z0-9]{11,30}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)),
    # Strasse + Hausnummer (deutsche Strassen-Suffixe)
    ("ADRESSE", re.compile(
        r"\b[A-Z\u00c4\u00d6\u00dc][\wA-Za-z\u00c4\u00d6\u00dc\u00e4\u00f6\u00fc\u00df.\-]*"
        r"(?:stra\u00dfe|strasse|str\.|weg|allee|platz|gasse|ring|damm|ufer)\s+\d+\s*[a-z]?\b",
        re.IGNORECASE)),
    # PLZ + Ort (5-stellige PLZ, dann Ortsname)
    ("PLZ_ORT", re.compile(
        r"\b\d{5}\s+[A-Z\u00c4\u00d6\u00dc][a-z\u00e4\u00f6\u00fc\u00df]+"
        r"(?:[ \-/][A-Z\u00c4\u00d6\u00dc][a-z\u00e4\u00f6\u00fc\u00df]+)*")),
    # Telefon (DE): muss mit +49 / 0049 / 0 beginnen, danach >= 6 Ziffern gesamt
    ("TEL", re.compile(
        r"(?:\+49|0049|0)(?:[\s\-/]?\(?\d{1,5}\)?)(?:[\s\-/]?\d{2,}){2,}")),
    # Datum: 12.05.2026  |  2026-05-12  |  12. Mai 2026
    ("DATUM", re.compile(
        r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b"
        r"|\b\d{4}-\d{2}-\d{2}\b"
        r"|\b\d{1,2}\.?\s*(?:" + _MONTHS + r")\s+\d{4}\b")),
]

# Optional, standardmaessig AUS: Geldbetraege sind i. d. R. keine PII und helfen
# dem Modell beim Entwurf. Auf Wunsch (maximale Schwaerzung) aktivierbar.
_MONEY_RULE = ("BETRAG", re.compile(
    r"\b\d{1,3}(?:[.\s]\d{3})*(?:,\d{2})?\s*(?:\u20ac|EUR|Euro)(?!\w)"))

# Restrisiko-Scan: was nach dem Maskieren NICHT mehr stehen darf (strukturiert).
_RESIDUAL_RULES: list = [
    ("E-Mail-Rest", re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    ("IBAN-Muster", re.compile(
        r"\b[A-Z]{2}\d{2}(?:[ ][A-Za-z0-9]{2,4})+\b"
        r"|\b[A-Z]{2}\d{2}[A-Za-z0-9]{11,30}\b")),
    ("Zahlencluster (>=5)", re.compile(r"(?<!\w)\d[\d\s\-/]{4,}\d(?!\w)")),
]


# -----------------------------------------------------------------------------
# Namen-Heuristik (Anrede + Grussformel) — erkennt Personennamen OHNE NER.
# Portiert aus anonymizer.py. Schliesst die Luecke im NER-losen Pfad
# (_PZ_FAST: /feedback-Speicherung + RAG-Query) und ergaenzt NER im Cloud-Pfad.
# -----------------------------------------------------------------------------
_HEUR_NAME = r"((?:Dr\.\s+|Prof\.\s+)?[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+){0,2})"

_HEUR_NAME_STOP = {
    "Damen", "Herren", "Herr", "Frau", "Team", "Kundenservice", "Kundendienst",
    "Support", "Service", "Ihr", "Ihre", "Euer", "Wir", "Sie", "Mit", "Viele",
    "Beste", "Herzliche", "Freundliche", "Liebe", "Lieber", "Sehr", "Hallo", "Guten",
    "Per", "Betreff", "Anbei", "Vielen", "Danke", "Gerne", "Respektvolle", "Respektvollen",
}

_HEUR_SALUTATION = re.compile(
    r"(?i:sehr\s+geehrte[r]?|liebe[r]?|hallo|guten\s+(?:tag|morgen|abend))"
    r"\s+(?:(?i:herr|frau)\s+)?" + _HEUR_NAME
)

_HEUR_GRUSS = r"gr(?:ü|ue|u)(?:ß|ss)(?:e[n]?)?"
_HEUR_GREETING = re.compile(
    r"(?i:mit\s+freundlichen\s+" + _HEUR_GRUSS +
    r"|(?:viele|beste|herzliche|liebe|freundliche|respektvolle[n]?|mit\s+besten)\s+" + _HEUR_GRUSS +
    r"|" + _HEUR_GRUSS + r"|mfg|lg)"
)

_HEUR_NAME_LINE = re.compile(
    r"^\s*(?:(?:Dr|Prof)\.?\s+)?(?:(?i:herr|frau)\s+)?"
    r"(?P<name>[A-ZÄÖÜ][a-zäöüß]+(?:[ \-][A-ZÄÖÜ][a-zäöüß]+){0,2})\s*$"
)


def _heur_clean_name(cand):
    cand = (cand or "").strip()
    if not cand or cand.split()[0] in _HEUR_NAME_STOP:
        return None
    return cand


def _heur_salutation_names(text: str) -> list:
    """Namen aus der Anrede (Empfaenger)."""
    out: list = []
    for m in _HEUR_SALUTATION.finditer(text):
        nm = _heur_clean_name(m.group(1))
        if nm and nm not in out:
            out.append(nm)
    return out


def _heur_closing_names(text: str) -> list:
    """Name(n) aus Grussformel/Signatur (Absender). Robust gegen Smileys/Zusatzzeilen."""
    lines = text.splitlines()
    greet_idx = -1
    for i, ln in enumerate(lines):
        if _HEUR_GREETING.search(ln):
            greet_idx = i
    if greet_idx < 0:
        return []
    gline = lines[greet_idx]
    m = _HEUR_GREETING.search(gline)
    rest = gline[m.end():] if m else ""
    rest = re.sub(r"^[\s,;:!.()\-=^_*~]+", "", rest).strip()
    if rest:
        mm = _HEUR_NAME_LINE.match(rest)
        if mm:
            nm = _heur_clean_name(mm.group("name"))
            if nm:
                return [nm]
    for ln in lines[greet_idx + 1: greet_idx + 6]:
        if not ln.strip():
            continue
        mm = _HEUR_NAME_LINE.match(ln)
        if mm:
            nm = _heur_clean_name(mm.group("name"))
            if nm:
                return [nm]
    return []


def _heuristic_name_spans(text: str) -> list:
    """Anrede-/Gruss-Namen als Spans (alle Vorkommen). Greift OHNE NER."""
    names = set(_heur_salutation_names(text)) | set(_heur_closing_names(text))
    spans: list = []
    for name in names:
        for m in re.finditer(re.escape(name), text):
            spans.append(Span(m.start(), m.end(), "NAME", name, "heuristik", 0.85))
    return spans


# -----------------------------------------------------------------------------
# NER-Backend: lokal via Ollama (kein externer Dienst)
# -----------------------------------------------------------------------------

def make_ollama_ner(model: str = "mistral",
                    host: str = "http://localhost:11434",
                    timeout: int = 60) -> Callable[[str], list]:
    """
    Liefert eine NER-Funktion text -> list[Span], die das lokale Ollama-Modell
    nach Personen/Orten/Firmen fragt. Bleibt vollstaendig auf der Maschine.
    """
    system = (
        "Du bist ein praeziser NER-Extraktor. Gib AUSSCHLIESSLICH JSON zurueck im "
        "Format {\"entities\":[{\"text\":\"...\",\"label\":\"NAME|ORT|FIRMA\"}]}. "
        "NAME = Personennamen, ORT = Orte/Staedte/Regionen, FIRMA = Organisationen. "
        "Nur Entitaeten, die woertlich im Text stehen. Keine Erklaerung."
    )

    def _ner(text: str) -> list:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        req = urllib.request.Request(
            f"{host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data.get("message", {}).get("content", "{}")
        return _spans_from_ner_json(content, text)

    return _ner


def _spans_from_ner_json(content: str, text: str) -> list:
    """Parst die NER-JSON-Antwort und findet alle Offsets im Originaltext."""
    label_map = {"NAME": "NAME", "PER": "NAME", "PERSON": "NAME",
                 "ORT": "ORT", "LOC": "ORT", "GPE": "ORT",
                 "FIRMA": "FIRMA", "ORG": "FIRMA"}
    content = content.strip()
    # evtl. Codefences entfernen
    content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
    try:
        obj = json.loads(content)
    except json.JSONDecodeError:
        return []
    ents = obj.get("entities", obj if isinstance(obj, list) else [])
    spans: list = []
    for e in ents:
        if not isinstance(e, dict):
            continue
        surface = (e.get("text") or "").strip()
        raw_label = (e.get("label") or "").upper()
        label = label_map.get(raw_label)
        if not surface or not label:
            continue
        for m in re.finditer(re.escape(surface), text):
            spans.append(Span(m.start(), m.end(), label, surface, "ner", 0.9))
    return spans


# -----------------------------------------------------------------------------
# Kern: Pseudonymizer
# -----------------------------------------------------------------------------

class Pseudonymizer:
    def __init__(self,
                 ner_backend: Optional[Callable[[str], list]] = None,
                 enable_money: bool = False,
                 extra_terms: Optional[list] = None,
                 token_format: str = "[{label}_{n}]"):
        """
        ner_backend : Funktion text -> list[Span] (z. B. make_ollama_ner()).
        enable_money: Geldbetraege mit maskieren (Standard: nein).
        extra_terms : Blockliste [(begriff, label), ...], immer maskiert.
        token_format: Platzhalter-Muster. {label} und {n} werden ersetzt.
        """
        self.ner_backend = ner_backend
        self.enable_money = enable_money
        self.extra_terms = extra_terms or []
        self.token_format = token_format

    # ---- oeffentliche API ----

    def pseudonymize(self, text: str) -> PseudoResult:
        spans = self._collect_spans(text)
        spans = self._resolve_overlaps(spans)
        masked, mapping = self._apply(text, spans)
        residual = self.scan_residuals(masked, mapping)
        return PseudoResult(masked, mapping, spans, residual)

    def depseudonymize(self, model_output: str, mapping: dict) -> str:
        """Platzhalter -> Originalwerte. Laengste Tokens zuerst (NAME_12 vor NAME_1)."""
        out = model_output
        for token in sorted(mapping, key=len, reverse=True):
            out = out.replace(token, mapping[token])
        return out

    def scan_residuals(self, masked_text: str, mapping: dict) -> list:
        """Strukturierte PII, die nach dem Maskieren noch dasteht."""
        warnings: list = []
        tokens = set(mapping.keys())
        for label, rx in _RESIDUAL_RULES:
            for m in rx.finditer(masked_text):
                hit = m.group().strip()
                if any(tok in hit for tok in tokens):
                    continue  # ist Teil eines Platzhalters
                warnings.append({"typ": label, "fund": hit, "pos": m.start()})
        return warnings

    # ---- intern ----

    def _collect_spans(self, text: str) -> list:
        spans: list = []
        rules = list(_REGEX_RULES)
        if self.enable_money:
            rules.append(_MONEY_RULE)
        for label, rx in rules:
            for m in rx.finditer(text):
                spans.append(Span(m.start(), m.end(), label, m.group(), "regex"))
        # Blockliste (immer, case-insensitive, ganze Woerter wenn moeglich)
        for term, label in self.extra_terms:
            for m in re.finditer(r"\b" + re.escape(term) + r"\b", text, re.IGNORECASE):
                spans.append(Span(m.start(), m.end(), label, m.group(), "blockliste", 1.0))
        # Namen-Heuristik (Anrede/Gruss) — IMMER, auch ohne NER (schliesst /feedback + RAG-Query)
        spans.extend(_heuristic_name_spans(text))
        # NER zuletzt (niedrigere Prioritaet als strukturierte Treffer)
        if self.ner_backend is not None:
            try:
                spans.extend(self.ner_backend(text))
            except Exception as exc:  # NER darf den Lauf nie kippen
                spans.append(Span(0, 0, "_NER_FEHLER", str(exc), "ner", 0.0))
        return [s for s in spans if s.end > s.start]

    @staticmethod
    def _resolve_overlaps(spans: list) -> list:
        """Ueberlappungen aufloesen: laengerer Treffer gewinnt; bei Gleichstand
        gewinnt die hoehere Prioritaet (blockliste > regex > ner)."""
        prio = {"blockliste": 3, "regex": 2, "heuristik": 2, "ner": 1}
        ordered = sorted(
            spans,
            key=lambda s: (-(s.end - s.start), -prio.get(s.source, 0), s.start),
        )
        kept: list = []
        for s in ordered:
            if any(not (s.end <= k.start or s.start >= k.end) for k in kept):
                continue  # ueberlappt einen bereits akzeptierten Span
            kept.append(s)
        return sorted(kept, key=lambda s: s.start)

    def _apply(self, text: str, spans: list):
        """Spans durch stabile Platzhalter ersetzen (gleicher Wert -> gleicher Token)."""
        counters: dict = {}
        seen: dict = {}        # (label, normalisiert) -> token
        mapping: dict = {}     # token -> original
        out = []
        cursor = 0
        for s in spans:
            if s.label.startswith("_"):  # interne Fehler-Marker nicht ersetzen
                continue
            key = (s.label, s.text.casefold())
            token = seen.get(key)
            if token is None:
                counters[s.label] = counters.get(s.label, 0) + 1
                token = self.token_format.format(label=s.label, n=counters[s.label])
                seen[key] = token
                mapping[token] = s.text
            out.append(text[cursor:s.start])
            out.append(token)
            cursor = s.end
        out.append(text[cursor:])
        return "".join(out), mapping


# -----------------------------------------------------------------------------
# Demo (laeuft ohne Ollama dank Mock-NER)
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    demo_mail = (
        "Hallo Herr Mustermann,\n\n"
        "ich habe rund um Musterstadt nach Unternehmen geschaut und bin \u00fcber Ihr "
        "Online-Profil auf Sie aufmerksam geworden.\n\n"
        "Erreichbar bin ich unter 0123 456789 oder erika.beispiel@example.com. "
        "Mein B\u00fcro: Musterstra\u00dfe 19, 12345 Beispielstadt.\n\n"
        "Mit respektvollen Gr\u00fc\u00dfen\nErika Beispiel, Projektbetreuerin"
    )

    def mock_ner(text):  # so wie ein lokales NER-Modell es liefern wuerde
        out = []
        for term, label in [("Mustermann", "NAME"), ("Erika Beispiel", "NAME"),
                            ("Musterstadt", "ORT"), ("Beispielstadt", "ORT")]:
            for m in re.finditer(re.escape(term), text):
                out.append(Span(m.start(), m.end(), label, term, "ner"))
        return out

    pz = Pseudonymizer(ner_backend=mock_ner)
    res = pz.pseudonymize(demo_mail)

    print("=== WAS DAS MODELL SIEHT ===")
    print(res.masked_text)
    print("\n=== TRESOR (token -> original) ===")
    for k, v in res.mapping.items():
        print(f"  {k:12} -> {v}")
    print("\n=== RESTRISIKO ===")
    print(res.residual_warnings or "  keine strukturierten PII-Reste gefunden")

    # Modell-Antwort simulieren (nutzt die Platzhalter) und zurueck-uebersetzen
    fake_model_answer = (
        "Sehr geehrte [NAME_2], vielen Dank f\u00fcr Ihre Nachricht. Ich habe aktuell "
        "kein Interesse an einem Wechsel. Mit freundlichen Gr\u00fc\u00dfen [NAME_1]"
    )
    print("\n=== ENTWURF NACH DE-PSEUDONYMISIERUNG ===")
    print(pz.depseudonymize(fake_model_answer, res.mapping))
