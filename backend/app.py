"""
Mail-Assistent - lokaler FastAPI-Endpoint.

Use-Case: Der Nutzer ERHAELT eine E-Mail und moechte schnell einen hoeflichen
Antwortentwurf (Deutsch, Sie-Form), den er an den ABSENDER zuruecksendet.

Leit-Logik (Maskieren ist eine Funktion des Datenziels):
- Modus "lokal":  Daten verlassen die Maschine nicht -> KEIN Maskieren der
  Modell-Eingabe. Das lokale Modell bekommt den vollen Kontext (beste Entwuerfe).
- Modus "cloud":  Maskieren ist PFLICHT. Original -> lokal pseudonymisieren ->
  Restrisiko-TOR -> nur maskierten Text ans Modell -> lokal de-pseudonymisieren.
  (Externe Cloud-Anbindung folgt als eigener Schritt; bis dahin laeuft die
  Inferenz auf dem maskierten Text mit dem lokalen Modell - die Pipeline ist
  identisch, nur das Inferenz-Backend wird spaeter getauscht.)

Begriffe ehrlich: PSEUDONYMISIERUNG (umkehrbar, Daten bleiben personenbezogen),
nicht Anonymisierung. Der Tresor (token->original) bleibt lokal.

Signatur wird LOKAL eingesetzt ([SIGNATUR]-Platzhalter) und geht nie ans Modell.
Modell ist dynamisch waehlbar (/models); Default = performantestes lokales Modell.

Endpunkte: /health /models /draft /refine /pseudonymize /anonymize /feedback
"""
import json
import os
import re
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import memory
from pseudonymizer import Pseudonymizer, make_ollama_ner

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("MAIL_MODEL", "qwen2.5:7b")    # lokales Ollama-Modell, per MAIL_MODEL ueberschreibbar
NER_MODEL = os.environ.get("NER_MODEL", "")                   # leer = automatisch waehlen
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

SIG_TOKEN = "[SIGNATUR]"
# Begriffe, die kein nutzbares Chat-Sprachmodell sind (Embeddings) -> aus Auswahl filtern
_NON_CHAT = ("embed",)
# NER bevorzugt nicht-reasoning-Modelle (sauberes JSON, kein <think>)
_NER_PREFER = ("mistral-small", "mistral", "mixtral", "llama")
# Optionale Blockliste: Begriffe, die IMMER maskiert werden (z.B. bekannte Eigennamen/Orte,
# die NER nicht zuverlaessig erkennt). Leer lassen oder eigene eintragen, z.B. [("Musterstadt", "ORT")].
EXTRA_TERMS: list = []

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


# --- Prompt-Bau -------------------------------------------------------------

_LENGTH_HINT = {
    "knapp": "- Halte die Antwort knapp und auf den Punkt (etwa 2-3 Saetze).",
    "normal": "- Schreibe einen vollstaendigen, hoeflichen Antworttext: greife das Anliegen "
              "kurz auf, formuliere eine klare Position bzw. Antwort mit kurzer Begruendung und "
              "schliesse freundlich (etwa 5-8 Saetze, zwei bis drei Absaetze).",
    "ausfuehrlich": "- Schreibe einen ausfuehrlichen, sorgfaeltig ausformulierten Antworttext, "
                    "der auf die einzelnen Punkte der eingegangenen Mail eingeht, deine Position "
                    "nachvollziehbar begruendet und freundlich schliesst (mehrere Absaetze).",
}


# Richtungs-Hinweise (Stufe A: vom Nutzer FEST gewaehlt, noch keine intelligente Wahl)
_DIRECTION_HINT = {
    "zusagen": "- Der Nutzer moechte dem Anliegen ZUSAGEN. Formuliere eine freundliche, klare Zusage "
               "und gehe auf die offenen Punkte zustimmend ein.",
    "ablehnen": "- Der Nutzer moechte das Anliegen HOEFLICH ABLEHNEN. Lehne klar und bestimmt, aber "
                "freundlich ab; nenne knapp einen sachlichen Grund, ohne unnoetige Haerte.",
    "rueckfrage": "- Der Nutzer moechte eine RUECKFRAGE stellen. Bitte hoeflich um die noch fehlenden "
                  "Informationen bzw. Klaerung, statt das Anliegen schon abschliessend zu beantworten.",
    "termin": "- Der Nutzer moechte einen TERMIN VORSCHLAGEN. Schlage hoeflich ein bis zwei konkrete "
              "Terminoptionen vor und bitte um Bestaetigung.",
}


def compose_system(*, masked: bool, length: str, refine: bool = False, direction: str = "", custom_direction: str = "") -> str:
    intro = (
        "Du ueberarbeitest einen bestehenden Antwortentwurf auf eine E-Mail, die der Nutzer erhalten hat."
        if refine else
        "Du hilfst dem Nutzer, auf eine E-Mail zu antworten, die er ERHALTEN hat."
    )
    parts = [
        f"{intro} Verfasse einen hoeflichen, klaren Antwortentwurf in deutscher Sprache und in der "
        "Sie-Form, den der Nutzer an den ABSENDER der eingegangenen Mail zuruecksendet."
    ]
    if masked:
        parts.append(
            "In den Texten sind personenbezogene Daten durch Platzhalter in eckigen Klammern ersetzt "
            "(z.B. [NAME_1], [EMAIL_1], [IBAN_1]). Uebernimm diese Platzhalter EXAKT und unveraendert "
            "und erfinde KEINE echten Namen, Adressen oder Nummern."
        )
    parts += [
        "Anrede:",
        "- Sprich die Person an, die die eingegangene Mail unterschrieben hat (Absender, steht in der "
        "Grussformel/Signatur). Beginne z.B. mit 'Guten Tag <Absender>,'.",
        "- Der Name in der ANREDE der eingegangenen Mail ist der EMPFAENGER (der Nutzer selbst) - "
        "sprich ihn NICHT an.",
        "- Ist kein Absender erkennbar, nutze 'Sehr geehrte Damen und Herren,'.",
        "Inhalt:",
    ]
    if refine:
        parts.append("- Setze den Aenderungswunsch des Nutzers praezise um und behalte den uebrigen Inhalt bei.")
    if custom_direction.strip():
        direction_hint = ('- Der Nutzer gibt die Richtung der Antwort selbst vor: '
                          f'"{custom_direction.strip()}". Setze diese Vorgabe praezise und sinngemaess um.')
    else:
        direction_hint = _DIRECTION_HINT.get(direction) or (
            "- Gehe sachlich auf das Anliegen ein. Unerwuenschte Werbung oder Kaltakquise lehnst du "
            "hoeflich, aber klar und bestimmt ab.")
    parts += [
        direction_hint,
        _LENGTH_HINT.get(length, _LENGTH_HINT["normal"]),
        "Form:",
        "- Gib AUSSCHLIESSLICH den fertigen Antworttext aus (Anrede bis Signatur). Keine Vorbemerkung, "
        "keine Erklaerung, keine Betreffzeile, kein Markdown.",
        f"- Beende mit der Grussformel 'Mit freundlichen Grüßen' (korrekt mit ü und ß) und in der "
        f"NAECHSTEN Zeile exakt der Zeile {SIG_TOKEN}.",
    ]
    return "\n".join(parts)


def build_rag_context(hits: list[dict]) -> str:
    if not hits:
        return ""
    lines = ["Zur Orientierung einige aehnliche, frueher beantwortete Faelle. "
             "Nutze sie nur als Vorbild fuer Ton und Inhalt, kopiere NICHT woertlich:"]
    for i, h in enumerate(hits, 1):
        lines.append(f"\nFall {i}:")
        if h.get("summary"):
            lines.append(f"  Anliegen: {h['summary']}")
        if h.get("antwort"):
            lines.append(f"  Damalige Antwort: {h['antwort']}")
    return "\n".join(lines)


# --- Analyse (Schritt 1: Zusammenfassung + Antwortbedarf) -------------------

def compose_analyze_system(*, masked: bool) -> str:
    parts = [
        "Du analysierst eine E-Mail, die der Nutzer ERHALTEN hat. Extrahiere TREU und nur aus dem, "
        "was woertlich in der Mail steht (nichts erfinden, nichts hinzudichten):",
        "- summary: 1-2 Saetze, worum es in der Mail geht.",
        "- action_items: die konkreten Punkte mit Antwortbedarf (Fragen, Forderungen, Fristen/Termine, "
        "erwartete Zusagen) als kurze Stichpunkte. Gibt es keine, liefere eine leere Liste.",
        "- suggested_directions: die fuer DIESE Mail sinnvollen Antwort-Richtungen (1 bis 3), je als "
        "Objekt {\"key\": EINER von [zusagen, ablehnen, rueckfrage, termin], \"label\": kurzer, "
        "konkreter Button-Text passend zur Mail, z.B. 'Liefertermin zusagen' oder 'Nach Details fragen'}. "
        "Nur Richtungen, die wirklich zur Mail passen; die wichtigste zuerst. Passt nichts -> leere Liste.",
        "Wenn etwas unklar oder nicht eindeutig erkennbar ist, schreibe woertlich 'nicht sicher erkannt' "
        "statt zu raten.",
    ]
    if masked:
        parts.append(
            "In der Mail sind personenbezogene Daten durch Platzhalter ([NAME_1], [EMAIL_1] ...) ersetzt. "
            "Uebernimm diese Platzhalter EXAKT und unveraendert; erfinde keine echten Namen oder Nummern."
        )
    parts.append(
        'Antworte AUSSCHLIESSLICH mit JSON in genau diesem Format: '
        '{"summary": "...", "action_items": ["...", "..."], '
        '"suggested_directions": [{"key": "...", "label": "..."}]}. Kein Markdown, keine Erklaerung.'
    )
    return "\n".join(parts)


def parse_analysis(raw: str) -> dict:
    """Parst die JSON-Analyse robust. Fallback: roher Text als summary, keine Vorschlaege."""
    txt = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        obj = json.loads(txt)
        summary = str(obj.get("summary", "")).strip()
        items = obj.get("action_items", [])
        items = items if isinstance(items, list) else []
        # suggested_directions: nur bekannte keys (gegen _DIRECTION_HINT) mit nicht-leerem Label
        sd = obj.get("suggested_directions", [])
        suggested = []
        if isinstance(sd, list):
            for d in sd:
                if not isinstance(d, dict):
                    continue
                key = str(d.get("key", "")).strip().lower()
                label = str(d.get("label", "")).strip()
                if key in _DIRECTION_HINT and label and not any(s["key"] == key for s in suggested):
                    suggested.append({"key": key, "label": label})
        return {"summary": summary,
                "action_items": [str(x).strip() for x in items if str(x).strip()],
                "suggested_directions": suggested}
    except Exception:  # noqa: BLE001
        return {"summary": txt, "action_items": [], "suggested_directions": []}


# Abschliessende Grussformel auf EIGENER Zeile, umlaut-/ss-tolerant.
# fullmatch -> eine Grussformel MITTEN im Satz wird NICHT erfasst.
_GRUSS_ROOT = r"gr(?:ü|ue|u)(?:ß|ss)e?n?"
_GREETING_LINE_RE = re.compile(
    rf"(?:mit\s+)?(?:(?:freundlich|herzlich|best|viel|lieb)\w*\s+)?{_GRUSS_ROOT}[,.!]?",
    re.IGNORECASE,
)


def _strip_model_self_signature(text: str) -> str | None:
    """Erkennt eine vom Modell selbst erzeugte ABSCHLIESSENDE Signatur-Sequenz
    (Grussformel-Zeile + erfundene Namens-/Signaturzeile(n) am Mail-ENDE) und gibt
    den Text bis EINSCHLIESSLICH der Grussformel-Zeile zurueck (erfundene Zeilen entfernt).
    None -> keine solche Sequenz erkennbar (dann wird nichts angefasst).
    """
    lines = text.rstrip().split("\n")
    gi = None
    for i in range(len(lines) - 1, -1, -1):
        if _GREETING_LINE_RE.fullmatch(lines[i].strip()):
            gi = i
            break
    if gi is None:
        return None
    # Nur als ABSCHLIESSENDE Sequenz akzeptieren: nach der Grussformel nur wenige, kurze,
    # signaturartige Zeilen (kein Fliesstext, kein Satzende) -> sonst unangetastet lassen.
    trailing = [ln.strip() for ln in lines[gi + 1:] if ln.strip()]
    if len(trailing) > 4:
        return None
    for ln in trailing:
        if len(ln) > 60 or re.search(r"[.!?]$", ln):
            return None
    return "\n".join(lines[:gi + 1]).rstrip()


def apply_signature(text: str, signature: str) -> str:
    """Stellt sicher, dass der Entwurf mit GENAU EINER Signatur endet.

    1) Soll-Fall: das Modell hat den [SIGNATUR]-Platzhalter gesetzt -> ersetzen.
    2) Das Modell hat (wie qwen3:8b) selbst Grussformel + erfundene Signaturzeile(n)
       erzeugt -> nur die abschliessende Sequenz durch die echte Signatur ersetzen.
    3) Fallback: keine abschliessende Grussformel -> echte Signatur anhaengen.
    Der Code garantiert das Ergebnis - unabhaengig von der Modell-Laune.
    """
    sig = (signature or "").strip()

    # 1) Platzhalter vorhanden (Soll-Fall)
    if SIG_TOKEN in text:
        if sig:
            return text.replace(SIG_TOKEN, sig)
        return re.sub(r"\n*\[SIGNATUR\]\s*$", "", text).rstrip()

    # 2) Modell hat selbst eine Schluss-Signatur erzeugt -> nur die abschliessende Sequenz ersetzen
    body = _strip_model_self_signature(text)
    if body is not None:
        return body + ("\n" + sig if sig else "")

    # 3) Fallback: Signatur anhaengen, falls noch keine vorhanden
    if sig and sig not in text:
        return text.rstrip() + "\n" + sig
    return text


def _entities_from_mapping(mapping: dict) -> list:
    """token->original  ->  UI-Liste [{type, original, placeholder}]."""
    out = []
    for token, original in mapping.items():
        m = re.match(r"\[([A-Z_]+)_\d+\]", token)
        out.append({"type": m.group(1) if m else "PII", "original": original, "placeholder": token})
    return out


# --- Ollama / Modelle -------------------------------------------------------

def _is_chat_model(name: str) -> bool:
    return bool(name) and not any(t in name.lower() for t in _NON_CHAT)


async def list_models() -> list:
    try:
        async with httpx.AsyncClient(timeout=5) as c:
            r = await c.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
            return [n for n in names if _is_chat_model(n)]
    except Exception:  # noqa: BLE001
        return []


async def resolve_ner_model() -> str | None:
    """Geeignetes lokales NER-Modell (nicht-reasoning bevorzugt). None = keins -> Cloud-Tor blockt."""
    if NER_MODEL:
        return NER_MODEL
    models = await list_models()
    for pref in _NER_PREFER:
        for m in models:
            if m.startswith(pref):
                return m
    return None


async def _ollama_chat(model: str, system: str, user: str, temperature: float, fmt: str | None = None) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": temperature},
    }
    if fmt:
        payload["format"] = fmt
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            r.raise_for_status()
            return r.json()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Ollama-Call fehlgeschlagen: {e}")


def _metrics(data: dict):
    tokens = int(data.get("eval_count", 0) or 0)
    seconds = (data.get("eval_duration", 0) or 0) / 1e9
    tps = tokens / seconds if seconds else 0.0
    return tokens, round(seconds, 2), round(tps, 1)


# --- Pseudonymisierung (Cloud-Pfad) ----------------------------------------

# Schnelle Regex-only-Instanz (ohne NER) fuer RAG-Query + Feedback-Speicherung
_PZ_FAST = Pseudonymizer(ner_backend=None, enable_money=False, extra_terms=EXTRA_TERMS)


async def _pseudonymize_full(text: str):
    """Volle Pseudonymisierung inkl. NER (fuer Cloud-Modus). Liefert (result, ner_model)."""
    ner_model = await resolve_ner_model()
    ner = make_ollama_ner(model=ner_model, host=OLLAMA_URL) if ner_model else None
    pz = Pseudonymizer(ner_backend=ner, enable_money=False, extra_terms=EXTRA_TERMS)
    return pz.pseudonymize(text), pz, ner_model


# --- App --------------------------------------------------------------------

app = FastAPI(title="Local AI Mail Assistant", version="0.5.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class DraftRequest(BaseModel):
    email_text: str = Field(..., min_length=1)
    temperature: float = Field(0.2, ge=0.0, le=1.0)
    mode: str = Field("lokal", description="lokal = kein Maskieren | cloud = Maskieren Pflicht")
    model: str = Field("", description="Sprachmodell (leer = Default)")
    use_rag: bool = Field(True)
    signature: str = Field("")
    length: str = Field("normal", description="knapp | normal | ausfuehrlich")
    direction: str = Field("", description="zusagen|ablehnen|rueckfrage|termin (leer = generisch)")
    custom_direction: str = Field("", description="frei formulierte Antwortrichtung; hat Vorrang vor direction")


class AnalyzeRequest(BaseModel):
    email_text: str = Field(..., min_length=1)
    temperature: float = Field(0.2, ge=0.0, le=1.0)
    mode: str = Field("lokal")
    model: str = Field("")


class RefineRequest(BaseModel):
    email_text: str = Field(..., min_length=1)
    current_draft: str = Field(..., min_length=1)
    instruction: str = Field(..., min_length=1)
    temperature: float = Field(0.3, ge=0.0, le=1.0)
    mode: str = Field("lokal")
    model: str = Field("")
    signature: str = Field("")
    length: str = Field("normal")


class FeedbackRequest(BaseModel):
    email_text: str = Field(..., min_length=1)
    approved_draft: str = Field(..., min_length=1)
    kategorie: str | None = Field(None)


class RagHit(BaseModel):
    summary: str = ""
    antwort: str = ""
    kategorie: str | None = None


class DraftResponse(BaseModel):
    draft: str
    mode: str
    pseudonymized: bool
    masked_input: str | None = None
    draft_masked: str | None = None
    entities: list = []
    residual_warnings: list = []
    blocked: bool = False
    rag_used: bool = False
    rag_hits: list[RagHit] = []
    model: str
    tokens: int = 0
    seconds: float = 0.0
    tokens_per_second: float = 0.0


def _resolve_model(requested: str) -> str:
    return requested.strip() if requested and requested.strip() else DEFAULT_MODEL


@app.get("/health")
async def health():
    ollama_ok = False
    models: list = []
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
            ollama_ok = True
            models = [m.get("name", "") for m in r.json().get("models", []) if _is_chat_model(m.get("name", ""))]
    except Exception:  # noqa: BLE001
        ollama_ok = False
    return {
        "ok": ollama_ok and DEFAULT_MODEL in models,
        "ollama": ollama_ok,
        "model": DEFAULT_MODEL,
        "model_available": DEFAULT_MODEL in models,
        "models": models,
        "ner_model": await resolve_ner_model(),
        "hindsight": await memory.is_available(),
    }


@app.get("/models")
async def models():
    return {"default": DEFAULT_MODEL, "models": await list_models(), "ner_model": await resolve_ner_model()}


@app.post("/pseudonymize")
async def pseudonymize_only(req: DraftRequest):
    """Vorschau der vollen Pseudonymisierung (inkl. NER)."""
    res, _pz, ner_model = await _pseudonymize_full(req.email_text)
    return {
        "masked": res.masked_text,
        "entities": _entities_from_mapping(res.mapping),
        "residual_warnings": res.residual_warnings,
        "ner_model": ner_model,
    }


# Alias (Rueckwaerts-Kompatibilitaet)
@app.post("/anonymize")
async def anonymize_alias(req: DraftRequest):
    return await pseudonymize_only(req)


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    """Schritt 1: Mail zusammenfassen + Punkte mit Antwortbedarf.
    GLEICHE Masking-Pipeline wie /draft: im Cloud-Modus laeuft die Mail durch
    Pseudonymisierung + Restrisiko-Tor, BEVOR sie ans Modell geht (kein Klartext-Leck),
    und die Analyse wird danach lokal de-pseudonymisiert.
    """
    model = _resolve_model(req.model)

    if req.mode == "cloud":
        res, pz, ner_model = await _pseudonymize_full(req.email_text)
        if ner_model is None or res.residual_warnings:
            reason = ([{"typ": "NER fehlt", "fund": "kein lokales NER-Modell verfuegbar", "pos": 0}]
                      if ner_model is None else []) + list(res.residual_warnings)
            return {"summary": "", "action_items": [], "suggested_directions": [], "mode": "cloud",
                    "pseudonymized": True, "blocked": True, "masked_input": res.masked_text,
                    "entities": _entities_from_mapping(res.mapping), "residual_warnings": reason, "model": model}
        system = compose_analyze_system(masked=True)
        data = await _ollama_chat(model, system, f"Eingegangene E-Mail:\n\n{res.masked_text}",
                                  req.temperature, fmt="json")
        parsed = parse_analysis(strip_think(data.get("message", {}).get("content", "")))
        summary = pz.depseudonymize(parsed["summary"], res.mapping)
        action_items = [pz.depseudonymize(x, res.mapping) for x in parsed["action_items"]]
        suggested = [{"key": d["key"], "label": pz.depseudonymize(d["label"], res.mapping)}
                     for d in parsed["suggested_directions"]]
        tokens, seconds, tps = _metrics(data)
        return {"summary": summary, "action_items": action_items, "suggested_directions": suggested,
                "mode": "cloud", "pseudonymized": True, "blocked": False, "masked_input": res.masked_text,
                "entities": _entities_from_mapping(res.mapping), "residual_warnings": res.residual_warnings,
                "model": model, "tokens": tokens, "seconds": seconds, "tokens_per_second": tps}

    # --- Modus lokal: KEIN Maskieren, voller Kontext ---
    system = compose_analyze_system(masked=False)
    data = await _ollama_chat(model, system, f"Eingegangene E-Mail:\n\n{req.email_text}",
                              req.temperature, fmt="json")
    parsed = parse_analysis(strip_think(data.get("message", {}).get("content", "")))
    tokens, seconds, tps = _metrics(data)
    return {"summary": parsed["summary"], "action_items": parsed["action_items"],
            "suggested_directions": parsed["suggested_directions"], "mode": "lokal",
            "pseudonymized": False, "blocked": False, "masked_input": None, "entities": [],
            "model": model, "tokens": tokens, "seconds": seconds, "tokens_per_second": tps}


@app.post("/draft", response_model=DraftResponse)
async def draft(req: DraftRequest):
    model = _resolve_model(req.model)

    if req.mode == "cloud":
        # 1) lokal pseudonymisieren (Pflicht)
        res, pz, ner_model = await _pseudonymize_full(req.email_text)
        # 2) Restrisiko-TOR: kein NER ODER strukturierte PII-Reste -> NICHT ans Modell
        if ner_model is None or res.residual_warnings:
            reason = ([{"typ": "NER fehlt", "fund": "kein lokales NER-Modell verfuegbar", "pos": 0}]
                      if ner_model is None else []) + list(res.residual_warnings)
            return DraftResponse(
                draft="", mode="cloud", pseudonymized=True, masked_input=res.masked_text,
                entities=_entities_from_mapping(res.mapping), residual_warnings=reason,
                blocked=True, model=model,
            )
        # 3) Inferenz auf maskiertem Text (Cloud-Anbindung folgt; bis dahin lokales Modell)
        system = compose_system(masked=True, length=req.length, direction=req.direction, custom_direction=req.custom_direction)
        data = await _ollama_chat(model, system, f"Eingegangene E-Mail:\n\n{res.masked_text}", req.temperature)
        raw = strip_think(data.get("message", {}).get("content", ""))
        final = pz.depseudonymize(raw, res.mapping)
        final = apply_signature(final, req.signature)
        tokens, seconds, tps = _metrics(data)
        return DraftResponse(
            draft=final, mode="cloud", pseudonymized=True, masked_input=res.masked_text,
            draft_masked=raw, entities=_entities_from_mapping(res.mapping),
            residual_warnings=res.residual_warnings, blocked=False, model=model,
            tokens=tokens, seconds=seconds, tokens_per_second=tps,
        )

    # --- Modus lokal: KEIN Maskieren, voller Kontext ---
    hits: list[dict] = []
    if req.use_rag:
        masked_query = _PZ_FAST.pseudonymize(req.email_text).masked_text  # DB-Query bleibt PII-arm
        hits = await memory.recall_similar(masked_query, k=3)
    system = compose_system(masked=False, length=req.length, direction=req.direction, custom_direction=req.custom_direction)
    if hits:
        system = system + "\n\n" + build_rag_context(hits)
    data = await _ollama_chat(model, system, f"Eingegangene E-Mail:\n\n{req.email_text}", req.temperature)
    raw = strip_think(data.get("message", {}).get("content", ""))
    final = apply_signature(raw, req.signature)
    tokens, seconds, tps = _metrics(data)
    return DraftResponse(
        draft=final, mode="lokal", pseudonymized=False, masked_input=None, draft_masked=None,
        entities=[], rag_used=bool(hits), rag_hits=[RagHit(**h) for h in hits],
        model=model, tokens=tokens, seconds=seconds, tokens_per_second=tps,
    )


@app.post("/refine", response_model=DraftResponse)
async def refine(req: RefineRequest):
    model = _resolve_model(req.model)

    if req.mode == "cloud":
        # Mail + Entwurf gemeinsam pseudonymisieren -> EIN Tresor, konsistente Tokens
        marker = "[[[ENTWURF]]]"
        res, pz, ner_model = await _pseudonymize_full(
            f"{req.email_text}\n\n{marker}\n\n{req.current_draft}")
        if ner_model is None or res.residual_warnings:
            reason = ([{"typ": "NER fehlt", "fund": "kein lokales NER-Modell verfuegbar", "pos": 0}]
                      if ner_model is None else []) + list(res.residual_warnings)
            return DraftResponse(draft="", mode="cloud", pseudonymized=True, blocked=True,
                                 masked_input=res.masked_text, residual_warnings=reason, model=model)
        masked_mail, _, masked_draft = res.masked_text.partition(marker)
        system = compose_system(masked=True, length=req.length, refine=True)
        user = (f"Eingegangene E-Mail:\n{masked_mail.strip()}\n\nBisheriger Entwurf:\n{masked_draft.strip()}\n\n"
                f"Aenderungswunsch: {req.instruction}\n\nGib den ueberarbeiteten Entwurf aus.")
        data = await _ollama_chat(model, system, user, req.temperature)
        raw = strip_think(data.get("message", {}).get("content", ""))
        final = apply_signature(pz.depseudonymize(raw, res.mapping), req.signature)
        tokens, seconds, tps = _metrics(data)
        return DraftResponse(draft=final, mode="cloud", pseudonymized=True, masked_input=masked_mail.strip(),
                             draft_masked=raw, entities=_entities_from_mapping(res.mapping),
                             model=model, tokens=tokens, seconds=seconds, tokens_per_second=tps)

    # lokal
    system = compose_system(masked=False, length=req.length, refine=True)
    user = (f"Eingegangene E-Mail:\n{req.email_text}\n\nBisheriger Entwurf:\n{req.current_draft}\n\n"
            f"Aenderungswunsch: {req.instruction}\n\nGib den ueberarbeiteten Entwurf aus.")
    data = await _ollama_chat(model, system, user, req.temperature)
    raw = strip_think(data.get("message", {}).get("content", ""))
    final = apply_signature(raw, req.signature)
    tokens, seconds, tps = _metrics(data)
    return DraftResponse(draft=final, mode="lokal", pseudonymized=False, model=model,
                         tokens=tokens, seconds=seconds, tokens_per_second=tps)


@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    """Freigegebenen Entwurf pseudonymisiert in Hindsight lernen (nur maskiert, Regex-Schicht)."""
    anfrage = _PZ_FAST.pseudonymize(req.email_text).masked_text
    antwort = _PZ_FAST.pseudonymize(req.approved_draft).masked_text
    stored = await memory.retain_pair(anfrage, antwort, req.kategorie)
    return {"stored": stored, "anfrage_masked": anfrage, "antwort_masked": antwort}


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
