# -*- coding: utf-8 -*-
"""Isolierte Tests der Pseudonymisierung (ohne LLM, ohne NER).

Prueft je Fall:
  1) LEAK:       bleibt eine bekannte PII im maskierten Text stehen?
  2) ROUND-TRIP: depseudonymize(masked, mapping) == original?

Ausfuehren:  python tests/test_pseudonymizer.py   (Exit 0 = alle gruen)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))

from pseudonymizer import Pseudonymizer

pz = Pseudonymizer(ner_backend=None)  # nur Regex + Anrede-/Gruss-Heuristik (kein NER noetig)

CASES = [
    ("Anrede + Signatur (Namen)",
     "Guten Tag Petra Beispiel,\n\nvielen Dank für Ihre Nachricht.\n\n"
     "Mit freundlichen Grüßen\nMax Mustermann",
     ["Petra Beispiel", "Max Mustermann"]),
    ("Strukturierte PII",
     "Hallo,\n\nbitte buchen Sie von IBAN DE12 3456 7890 1234 5678 90 ab. "
     "Erreichbar: max@example.com, 0123 456789. Anschrift: Musterstrasse 5, 12345 Musterstadt.\n\n"
     "Viele Grüße\nErika Beispiel",
     ["DE12 3456 7890 1234 5678 90", "max@example.com", "0123 456789",
      "Musterstrasse 5", "12345 Musterstadt", "Erika Beispiel"]),
    ("Stoppwort-Schutz (kein Fehl-Treffer)",
     "Sehr geehrte Damen und Herren,\n\nbitte um Rückmeldung.\n\n"
     "Mit freundlichen Grüßen\nIhr Support-Team",
     []),
]


def run() -> int:
    failed = 0
    for name, text, pii in CASES:
        res = pz.pseudonymize(text)
        leaks = [p for p in pii if p in res.masked_text]
        round_trip_ok = pz.depseudonymize(res.masked_text, res.mapping) == text
        ok = (not leaks) and round_trip_ok
        if not ok:
            failed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  leaks={leaks or 'keine'}  "
              f"round_trip={'ok' if round_trip_ok else 'FAIL'}")
    print(f"\n{len(CASES) - failed}/{len(CASES)} Tests bestanden.")
    return failed


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
