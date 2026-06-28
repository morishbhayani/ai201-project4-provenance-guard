"""Deeper calibration probe: does Signal 2's 'votes human' bias disappear once
the stylometric signal has enough text (150+ words) to work with?

Compares short vs long, AI vs human, and prints the stylometric sub-scores so
we can see whether vocabulary/repetition stop saturating at length.

Run:  python test_calibration_long.py
"""

from app import groq_signal, stylometric_signal, calculate_confidence_score, _classify_score

# ---- Long (~180 word) samples -------------------------------------------------

LONG_AI = (
    "Artificial intelligence represents a transformative paradigm shift in "
    "modern society. It is important to note that while the benefits of "
    "artificial intelligence are numerous, it is equally essential to consider "
    "the ethical implications of its deployment. Furthermore, stakeholders "
    "across various sectors must collaborate to ensure responsible "
    "implementation. Organizations should establish clear governance "
    "frameworks that prioritize transparency and accountability. Additionally, "
    "it is crucial to recognize that the integration of artificial "
    "intelligence into existing systems requires careful planning and "
    "consideration. Moreover, continuous monitoring and evaluation are "
    "necessary to mitigate potential risks. In conclusion, the responsible "
    "adoption of artificial intelligence can yield significant benefits, "
    "provided that appropriate safeguards are implemented. Stakeholders must "
    "remain vigilant and proactive in addressing the challenges that arise. "
    "Ultimately, a balanced and thoughtful approach will ensure that the "
    "advantages of artificial intelligence are realized while minimizing "
    "adverse outcomes for individuals and communities across diverse contexts."
)

LONG_HUMAN = (
    "ok so the trip was kind of a mess but in a good way? we missed the first "
    "train because i insisted we had time for coffee. we did not have time for "
    "coffee. so we sprinted, missed it anyway, and ended up sitting on a bench "
    "for ninety minutes watching pigeons fight over a croissant. honestly the "
    "highlight of the whole day. when we finally got to the coast it was "
    "drizzling, the kind of fine rain that soaks you without you noticing. my "
    "sister wanted to find that seafood shack her coworker swore by. closed. "
    "of course. so we got fish and chips from a place that smelled like a "
    "fryer and regret, and you know what, it was incredible. ate it on the "
    "rocks with cold fingers. she dropped a chip and a seagull took it like a "
    "missile. we laughed so hard i nearly cried. would i plan it better next "
    "time? probably not. that was the whole point i think."
)

LONG_FORMAL_HUMAN = (
    "The relationship between monetary policy and asset price inflation has "
    "been extensively studied, yet consensus remains elusive. Central banks "
    "face a fundamental tension between their mandate for price stability and "
    "the unintended consequences of prolonged accommodation. When rates remain "
    "low for extended periods, capital tends to migrate toward equities and "
    "real estate, inflating valuations beyond what fundamentals alone would "
    "justify. Critics argue this creates fragility: when the cycle turns, the "
    "correction can be abrupt and socially costly. Defenders counter that the "
    "alternative, premature tightening, risks choking off a fragile recovery "
    "and entrenching unemployment. My own reading of the evidence is that "
    "neither camp is wholly right. The data are noisy, the lags are long, and "
    "the counterfactuals are unknowable. What seems clear is that policymakers "
    "operate with far less precision than their public confidence suggests, "
    "and that humility, rather than doctrine, ought to guide decisions made "
    "under such pervasive uncertainty."
)

CASES = [
    ("LONG AI   (~150+ words, expect HIGH)",          LONG_AI),
    ("LONG HUMAN (~150+ words, expect LOW)",          LONG_HUMAN),
    ("LONG FORMAL HUMAN (~150+ words, expect MID)",   LONG_FORMAL_HUMAN),
]


def main():
    for name, text in CASES:
        s1 = groq_signal(text)
        s2 = stylometric_signal(text)
        combined = calculate_confidence_score(s1, s2)
        m = s2["metrics"]

        print("=" * 80)
        print(name)
        print(f"  words={m['total_words']} sentences={m['total_sentences']} "
              f"too_short={s2['too_short']}")
        print(f"  Signal 1 (Groq)      : {combined['signal_1_score']}  "
              f"({s1['classification']})")
        print(f"  Signal 2 (stylometry): {combined['signal_2_score']}  "
              f"({_classify_score(s2['signal_score'])})")
        print(f"     vocab_ai={s2['vocabulary_ai_score']} (TTR={m['type_token_ratio']})")
        print(f"     sentence_uniformity_ai={s2['sentence_uniformity_ai_score']} "
              f"(avg_len={m['avg_sentence_length']}, var={m['sentence_length_variance']})")
        print(f"     repetition_ai={s2['repetition_ai_score']} "
              f"(unique_bigram_ratio={m['unique_bigram_ratio']})")
        print(f"  COMBINED = {combined['combined_score']}  ->  {combined['label']}")
        print()


if __name__ == "__main__":
    main()
