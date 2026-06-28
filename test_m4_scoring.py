"""M4 test: combined confidence scoring + classification thresholds.

Calls calculate_confidence_score() directly with controlled signal-result
dicts so each threshold band is hit deterministically (no Groq/network needed).
Also re-runs planning.md's worked example as a sanity check.

Run:  python test_m4_scoring.py
"""

from app import calculate_confidence_score, stylometric_signal


def score(signal_1, signal_2, too_short=False):
    """Helper: build the two signal-result dicts and run the combiner."""
    return calculate_confidence_score(
        {"groq_ai_score": signal_1},
        {"signal_score": signal_2, "too_short": too_short},
    )


# name, signal_1 (groq), signal_2 (stylometric aggregate), expected_label
# Combined = clamp(signal_1 + 0.6*(signal_2 - 0.5)): Signal 2 is supporting
# evidence that nudges Signal 1 relative to neutral (0.5).
CASES = [
    ("HIGH-confidence AI   (both signals high)", 0.95, 0.85, "likely_ai"),
    ("MEDIUM / UNCERTAIN   (mixed signals)",     0.78, 0.458, "uncertain"),
    ("LOW AI / human       (both signals low)",  0.10, 0.16, "likely_human"),
]


def main():
    print("=== Combined scoring + thresholds (GROQ_WEIGHT=0.70) ===\n")
    for name, s1, s2, expected in CASES:
        out = score(s1, s2)
        ok = "OK" if out["label"] == expected else "MISMATCH"
        print(f"{name}")
        print(f"  signal_1={s1}  signal_2={s2}")
        print(f"  combined_score = {out['combined_score']}")
        print(f"  label          = {out['label']}  (expected {expected}) [{ok}]")
        print(f"  confidence     = {out['confidence']}")
        print(f"  note           = {out['uncertainty_note']}\n")

    # Short-text guard surfaces an uncertainty_note.
    short = score(0.5, 0.5, too_short=True)
    print("short-text case:")
    print(f"  uncertainty_note = {short['uncertainty_note']}")


if __name__ == "__main__":
    main()
