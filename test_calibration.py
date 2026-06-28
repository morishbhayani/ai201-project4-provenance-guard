"""Calibration test: run 4 deliberately chosen inputs through the full
pipeline (Signal 1 Groq + Signal 2 stylometric + combined scoring) and compare
the results against expectation.

Run:  python test_calibration.py
"""

from app import groq_signal, stylometric_signal, calculate_confidence_score, _classify_score

CASES = [
    (
        "A. Clearly AI-generated (expect HIGH -> likely_ai)",
        "Artificial intelligence represents a transformative paradigm shift in "
        "modern society. It is important to note that while the benefits of AI "
        "are numerous, it is equally essential to consider the ethical "
        "implications. Furthermore, stakeholders across various sectors must "
        "collaborate to ensure responsible deployment.",
    ),
    (
        "B. Clearly human-written (expect LOW -> likely_human)",
        "ok so i finally tried that new ramen place downtown and honestly? "
        "underwhelming. the broth was fine but they put WAY too much sodium in "
        "it and i was thirsty for like three hours after. my friend got the "
        "spicy version and said it was better. probably won't go back unless "
        "someone drags me there",
    ),
    (
        "C. Borderline: formal human writing (expect MID/HIGH)",
        "The relationship between monetary policy and asset price inflation has "
        "been extensively studied in the literature. Central banks face a "
        "fundamental tension between their mandate for price stability and the "
        "unintended consequences of prolonged low interest rates on equity and "
        "real estate valuations.",
    ),
    (
        "D. Borderline: lightly edited AI output (expect MID -> uncertain)",
        "I've been thinking a lot about remote work lately. There are genuine "
        "tradeoffs - flexibility and no commute on one side, isolation and "
        "blurred work-life boundaries on the other. Studies show productivity "
        "varies widely by individual and role type.",
    ),
]


def main():
    for name, text in CASES:
        s1 = groq_signal(text)
        s2 = stylometric_signal(text)
        combined = calculate_confidence_score(s1, s2)

        print("=" * 78)
        print(name)
        print(f"  Signal 1 (Groq)      : {combined['signal_1_score']}  "
              f"({s1['classification']}) - {s1['reason']}")
        print(f"  Signal 2 (stylometry): {combined['signal_2_score']}  "
              f"({_classify_score(s2['signal_score'])})")
        print(f"     vocab={s2['vocabulary_ai_score']}  "
              f"sentence_uniformity={s2['sentence_uniformity_ai_score']}  "
              f"repetition={s2['repetition_ai_score']}")
        print(f"     metrics: {s2['metrics']}")
        print(f"  COMBINED SCORE       : {combined['combined_score']}")
        print(f"  FINAL LABEL          : {combined['label']}")
        print(f"  confidence           : {combined['confidence']}")
        print(f"  uncertainty_note     : {combined['uncertainty_note']}")
        print()


if __name__ == "__main__":
    main()
