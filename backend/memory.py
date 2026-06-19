"""
Hindsight-RAG-Anbindung (optional, graceful).

Speichert und holt NUR anonymisierte Mail/Antwort-Paare -> die Vektor-DB sieht
nie Klartext-PII. Das ist das DSGVO-Kernargument der Demo.

Faellt bei Nichterreichbarkeit lautlos auf "kein RAG" zurueck, damit /draft
auch ohne Hindsight immer funktioniert.

Datenmodell pro Memory:
  content  = anonymisierte Anfrage         (Basis fuer die semantische Suche)
  context  = "MUSTERANTWORT_ROH: <text>"   (wird von recall unveraendert geliefert)
  metadata = {antwort, kategorie}          (wird von recall unveraendert geliefert)
"""
import os

import httpx

# RAG/Gedaechtnis ist OPTIONAL und standardmaessig AUS. Zum Einschalten:
#   MAIL_RAG_ENABLED=1  setzen UND einen Hindsight-kompatiblen Endpoint
#   (HINDSIGHT_URL) bereitstellen. Ohne das laeuft alles vollstaendig ohne RAG.
RAG_ENABLED = os.environ.get("MAIL_RAG_ENABLED", "0").lower() in ("1", "true", "yes", "on")
HINDSIGHT_URL = os.environ.get("HINDSIGHT_URL", "http://127.0.0.1:8888")
HINDSIGHT_BANK = os.environ.get("HINDSIGHT_BANK", "mail-assistant")
_BASE = f"{HINDSIGHT_URL}/v1/default/banks/{HINDSIGHT_BANK}"
_PREFIX = "MUSTERANTWORT_ROH:"


async def is_available() -> bool:
    if not RAG_ENABLED:
        return False
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(f"{HINDSIGHT_URL}/health")
            return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


async def recall_similar(query_masked: str, k: int = 3) -> list[dict]:
    """Aehnliche frueher beantwortete Faelle. query_masked MUSS bereits maskiert sein."""
    if not RAG_ENABLED:
        return []
    payload = {"query": query_masked, "max_tokens": 700}
    try:
        async with httpx.AsyncClient(timeout=8) as c:
            r = await c.post(f"{_BASE}/memories/recall", json=payload)
            r.raise_for_status()
            data = r.json()
    except Exception:  # noqa: BLE001
        return []

    out: list[dict] = []
    seen: set[str] = set()
    for res in (data.get("results") or []):
        antwort = (res.get("context") or "").strip()
        if antwort.startswith(_PREFIX):
            antwort = antwort[len(_PREFIX):].strip()
        meta = res.get("metadata") or {}
        if not antwort:
            antwort = meta.get("antwort", "")
        if not antwort or antwort in seen:   # Hindsight liefert pro Memory mehrere Fakten
            continue
        seen.add(antwort)
        out.append({
            "summary": res.get("text", ""),
            "antwort": antwort,
            "kategorie": meta.get("kategorie"),
        })
        if len(out) >= k:
            break
    return out


async def retain_pair(anfrage_masked: str, antwort_masked: str, kategorie: str | None = None) -> bool:
    """Speichert ein anonymisiertes Paar. Beide Texte MUESSEN maskiert sein."""
    if not RAG_ENABLED:
        return False
    item = {
        "content": anfrage_masked,
        "context": f"{_PREFIX} {antwort_masked}",
        "metadata": {"antwort": antwort_masked, "kategorie": kategorie or "allgemein"},
        "tags": [f"kategorie:{kategorie or 'allgemein'}"],
    }
    payload = {"items": [item], "async": False}
    for attempt in range(2):  # ein Retry gegen GPU-Contention/Timeout der LLM-Konsolidierung
        try:
            async with httpx.AsyncClient(timeout=90) as c:
                r = await c.post(f"{_BASE}/memories", json=payload)
                r.raise_for_status()
                return True
        except Exception:  # noqa: BLE001
            if attempt == 1:
                return False
    return False
