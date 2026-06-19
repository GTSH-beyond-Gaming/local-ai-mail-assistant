# Local AI Mail Assistant

> Ein **vollständig lokaler** Assistent für E-Mail-Antwortentwürfe (Deutsch) mit **reversibler PII-Pseudonymisierung** — gedacht als ehrliche, nachvollziehbare Demo, wie sich KI-Unterstützung und Datenschutz verbinden lassen.
>
> *A fully local assistant for drafting German e-mail replies, with reversible PII pseudonymisation. Runs offline against a local LLM (Ollama); no data leaves the machine.*

---

## Worum es geht

Eingehende E-Mail rein → Zusammenfassung + Antwortrichtung wählen → höflicher Antwortentwurf raus. Die Inferenz läuft über ein **lokales** Sprachmodell ([Ollama](https://ollama.com)). Personenbezogene Daten verlassen die Maschine nie im Klartext.

Das **Herzstück** ist die Pseudonymisierung in [`backend/pseudonymizer.py`](backend/pseudonymizer.py): sie erkennt personenbezogene Daten, ersetzt sie durch **stabile, umkehrbare** Platzhalter (`[NAME_1]`, `[IBAN_1]` …), lässt das Modell nur den maskierten Text sehen und setzt die Originalwerte danach wieder ein.

## ⚠️ Ehrliche Grenzen (bitte lesen)

Dieses Projekt ist eine **Demo und ein Baustein**, **kein** zertifiziertes Anonymisierungswerkzeug:

- Die Maskierung erkennt **strukturierte** PII (IBAN, E-Mail, Telefon, Adresse, PLZ/Ort, Datum) per Regex **zuverlässig**, sowie **Namen aus Anrede und Grußformel** per Heuristik.
- Sie erkennt **NICHT zuverlässig jeden Namen im Fließtext** (z. B. „meine Kollegin Anna Richter"). Mit optionalem lokalem NER-Modell wird die Erkennung besser, aber **nie zu 100 %**.
- Es bleibt damit **Pseudonymisierung** (Art. 4 Nr. 5 DSGVO, umkehrbar), **nicht Anonymisierung**. Die Daten bleiben personenbezogen.
- **Menschliche Prüfung ist Pflicht.** Wer höhere Sicherheit braucht: gutes NER (z. B. Presidio + spaCy) + kuratierte Blockliste + Sichtprüfung der erkannten Zuordnungen.

Kurz: ein guter, transparenter Schutzmechanismus — **kein** Freifahrtschein, sensible Daten unkontrolliert zu verarbeiten.

## Funktionen

- **Zwei-Schritt-Fluss:** Mail analysieren (Zusammenfassung + offene Punkte) → Richtung wählen → Antwort erzeugen.
- **Antwort-Steuerung:** Modellwahl, Temperatur, Länge, Signatur (lokal eingesetzt, geht nie ans Modell), feste Richtungen *oder* eigene Freitext-Vorgabe.
- **Zwei Modi:**
  - `lokal` — kein Maskieren, voller Kontext bleibt auf der Maschine (beste Qualität).
  - `cloud` (Demo) — demonstriert die Pseudonymisierungs-Pipeline inkl. **Restrisiko-Tor**: bleiben nach dem Maskieren noch strukturierte PII-Reste übrig, wird **nichts** ans Modell gegeben. *(Die externe Cloud-Anbindung selbst ist bewusst nicht enthalten — die Pipeline ist der Punkt.)*
- **Optionales Gedächtnis (RAG):** ähnliche, früher beantwortete Fälle als Vorbild — **nur anonymisiert** gespeichert. Standardmäßig **aus** (siehe unten).

## Architektur

```
Browser (frontend/index.html, Vanilla JS, kein Build)
        │  fetch
FastAPI (backend/app.py)
        ├── pseudonymizer.py   ← reversible Maskierung (NER optional + Regex + Heuristik)
        ├── anonymizer.py      ← schlanke Anrede-/Gruß-Namen-Variante
        └── memory.py          ← optionaler RAG-Adapter (default aus)
        │  HTTP
Ollama (lokales LLM)
```

Nur Python-Standardbibliothek im Pseudonymizer (kein Presidio/spaCy nötig). Web-Stack: FastAPI + Uvicorn + httpx.

## Voraussetzungen

- Python 3.12+
- [Ollama](https://ollama.com) lokal installiert und ein Modell gezogen, z. B.:
  ```
  ollama pull qwen2.5:7b
  ```
  (Für die optionale Maskierung im `cloud`-Modus zusätzlich ein NER-taugliches Modell, z. B. `ollama pull mistral-small`.)

## Setup & Start

```bash
cd backend
python -m venv .venv
# Windows:  .venv\Scripts\activate     |  Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Dann **http://127.0.0.1:8000/** im Browser öffnen. (FastAPI liefert das Frontend gleich mit aus.)

### Konfiguration (Umgebungsvariablen)

| Variable | Default | Zweck |
|----------|---------|-------|
| `MAIL_MODEL` | `qwen2.5:7b` | Sprachmodell für die Entwürfe |
| `NER_MODEL` | *(leer = auto)* | NER-Modell für die Maskierung (`cloud`-Modus) |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama-Endpoint |
| `MAIL_RAG_ENABLED` | `0` | RAG/Gedächtnis einschalten (`1`) |
| `HINDSIGHT_URL` | `http://127.0.0.1:8888` | Endpoint des Vektorspeichers (nur bei RAG) |

### RAG/Gedächtnis (optional)

Standardmäßig **aus**. Zum Einschalten `MAIL_RAG_ENABLED=1` setzen **und** einen kompatiblen Vektorspeicher-/RAG-Endpoint unter `HINDSIGHT_URL` bereitstellen (erwartet wird die einfache HTTP-API aus `backend/memory.py`). Gespeichert werden **ausschließlich pseudonymisierte** Paare. Ohne RAG funktioniert der Assistent vollständig.

## Schnelltest der Pseudonymisierung (ohne LLM)

```bash
cd backend
python pseudonymizer.py     # zeigt Maskierung, Tresor (Token→Original) und Restrisiko-Scan
python anonymizer.py        # schlanke Anrede-/Gruß-Variante inkl. Round-Trip-Check
```

## Datenschutz-Hinweis

Dieses Repository ist eine technische Demonstration und **keine Rechtsberatung**. Für den datenschutzkonformen Einsatz (Rechtsgrundlage, Verzeichnis von Verarbeitungstätigkeiten, ggf. AVV, technische und organisatorische Maßnahmen) ist der jeweilige Verantwortliche zuständig. Siehe **Ehrliche Grenzen** oben.

## Lizenz

[MIT](LICENSE) — frei nutzbar, ohne Gewährleistung.
