"""Interactive tester for Provenance Guard.

Paste any text and see the full classification (both signals + combined score).
No server needed.

Run:  python try_it.py
Then type/paste your text, press Enter, then Ctrl-D (Mac/Linux) to submit.
Type 'quit' on a line by itself to exit.
"""

import sys

from app import groq_signal, stylometric_signal, calculate_confidence_score, _classify_score


def analyze(text):
    s1 = groq_signal(text)
    s2 = stylometric_signal(text)
    combined = calculate_confidence_score(s1, s2)

    print("\n" + "-" * 60)
    print(f"RESULT      : {combined['label'].upper()}")
    print(f"combined    : {combined['combined_score']}")
    print(f"confidence  : {combined['confidence']}")
    print(f"Signal 1 (Groq)      : {combined['signal_1_score']}  "
          f"({s1['classification']}) - {s1['reason']}")
    print(f"Signal 2 (stylometry): {combined['signal_2_score']}  "
          f"({_classify_score(s2['signal_score'])})")
    print(f"   vocab={s2['vocabulary_ai_score']}  "
          f"sentence_uniformity={s2['sentence_uniformity_ai_score']}  "
          f"repetition={s2['repetition_ai_score']}")
    if combined["uncertainty_note"]:
        print(f"note        : {combined['uncertainty_note']}")
    if s2["caveat"]:
        print(f"caveat      : {s2['caveat']}")
    print("-" * 60 + "\n")


def main():
    print("Paste text, then press Ctrl-D to analyze. Ctrl-C to quit.\n")
    while True:
        print(">>> Enter text (Ctrl-D when done):")
        try:
            text = sys.stdin.read()
        except KeyboardInterrupt:
            break
        if not text.strip():
            break
        analyze(text.strip())


if __name__ == "__main__":
    main()
