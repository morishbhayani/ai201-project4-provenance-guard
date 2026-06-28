"""Independent Signal 1 vs Signal 2 comparison.

Runs both detection signals on the SAME sample inputs used for Signal 1
(see test_groq_signal.py) WITHOUT going through the /submit endpoint, and
reports where the two signals agree or disagree.

Run:  python test_signal_comparison.py
"""

from app import groq_signal, stylometric_signal

# Same inputs used to test Signal 1 in test_groq_signal.py.
TEST_CASES = [
    (
        "AI-like (polished/generic)",
        "Artificial intelligence is transforming numerous industries across "
        "the globe. It offers significant benefits, including increased "
        "efficiency, improved accuracy, and reduced operational costs. "
        "However, it also presents certain challenges that must be carefully "
        "considered. Overall, the responsible adoption of AI can lead to "
        "positive outcomes for businesses and society alike.",
    ),
    (
        "Human-like (personal/uneven)",
        "Honestly? I burned the toast again. Third time this week. My cat just "
        "stared at me like I'd personally offended her ancestors, then knocked "
        "my pen off the desk out of spite. I love that little gremlin.",
    ),
    (
        "Very short / ambiguous",
        "The sky was quiet tonight.",
    ),
]


def classify(score):
    """Map a [0,1] AI score to a class using planning.md thresholds."""
    if score >= 0.80:
        return "likely_ai"
    if score <= 0.30:
        return "likely_human"
    return "uncertain"


def main():
    for name, text in TEST_CASES:
        s1 = groq_signal(text)
        s2 = stylometric_signal(text)

        s1_class = s1["classification"]
        s2_class = classify(s2["signal_score"])
        agree = "AGREE" if s1_class == s2_class else "DISAGREE"

        print("=" * 72)
        print(f"INPUT: {name}")
        print(f"  Signal 1 (Groq):   {s1_class}  "
              f"(groq_ai_score={s1['groq_ai_score']:.2f}, "
              f"confidence={s1['confidence']:.2f})")
        print(f"  Signal 2 metrics:  {s2['metrics']}")
        print(f"  Signal 2 scores:   vocab={s2['vocabulary_ai_score']}, "
              f"sentence={s2['sentence_uniformity_ai_score']}, "
              f"repetition={s2['repetition_ai_score']}")
        print(f"  Signal 2 final:    {s2['signal_score']} -> {s2_class}")
        print(f"  Signal 2 says:     {s2['explanation']}")
        if s2["caveat"]:
            print(f"  Caveat:            {s2['caveat']}")
        print(f"  --> {agree}")
        print(f"      {interpret(s1_class, s2_class)}")
        print()


def interpret(s1_class, s2_class):
    if s1_class == s2_class:
        return ("Both signals point the same way, so the ensemble will be "
                "confident in this direction.")
    return ("Signals diverge: the LLM read the style differently than the "
            "structural metrics. Because Groq carries 0.50 weight and the "
            "stylometric signals 0.50, disagreement tends to pull the final "
            "weighted score toward the uncertain band - the conservative, "
            "false-positive-avoiding outcome planning.md intends.")


if __name__ == "__main__":
    main()
