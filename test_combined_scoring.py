"""Combined-scoring test on 3 clearly different text inputs.

Runs the full pipeline (Signal 1 Groq + Signal 2 stylometric +
calculate_confidence_score) WITHOUT the /submit endpoint and shows that the
combined score varies meaningfully across inputs.

Run:  python test_combined_scoring.py
"""

from app import groq_signal, stylometric_signal, calculate_confidence_score, _classify_score

CASES = [
    (
        "1. Polished / uniform / generic (expect closer to likely_ai)",
        "Artificial intelligence is transforming numerous industries across "
        "the modern world. It provides significant benefits, including "
        "increased efficiency, improved accuracy, and reduced operational "
        "costs. Organizations are adopting these technologies to remain "
        "competitive. Nevertheless, certain challenges must be carefully "
        "considered. Overall, the responsible adoption of artificial "
        "intelligence can deliver positive outcomes for businesses everywhere.",
    ),
    (
        "2. Casual / irregular / human (expect closer to likely_human)",
        "Ok so I tried making sourdough again. Disaster. The starter smelled "
        "like nail polish remover and my kitchen looked like a flour bomb went "
        "off. My roommate walked in, took one look, and just left. Honestly? "
        "Fair. I'll try again next weekend, maybe. Or buy bread like a normal "
        "person who values their dignity and their floors.",
    ),
    (
        "3. Mixed / ambiguous (expect uncertain)",
        "The museum opened a new exhibit last month. It features several "
        "paintings from the early modern period, along with some sculptures. "
        "I visited on a quiet afternoon. The lighting was nice, and a few "
        "rooms felt a little crowded. It was a decent way to spend a couple "
        "of hours, though I am not sure I would go back very soon.",
    ),
]


def main():
    for name, text in CASES:
        s1 = groq_signal(text)
        s2 = stylometric_signal(text)
        combined = calculate_confidence_score(s1, s2)

        s1_class = s1["classification"]
        s2_class = _classify_score(s2["signal_score"])
        agree = "AGREE" if s1_class == s2_class else "DISAGREE"

        print("=" * 74)
        print(name)
        print(f"  Signal 1 score : {combined['signal_1_score']}  ({s1_class})")
        print(f"  Signal 2 score : {combined['signal_2_score']}  ({s2_class})")
        print(f"  Combined score : {combined['combined_score']}")
        print(f"  Final label    : {combined['label']}")
        print(f"  Confidence     : {combined['confidence']}")
        print(f"  Explanation    : {combined['confidence_explanation']}")
        print(f"  Uncertainty    : {combined['uncertainty_note']}")
        print(f"  Signals        : {agree}")
        print()


if __name__ == "__main__":
    main()
