"""Standalone test for the Groq detection signal.

Calls groq_signal() directly (without the Flask endpoint) on a few
representative inputs and prints the structured output so the signal can be
inspected before relying on it in the pipeline.

Run:  python test_groq_signal.py
"""

import json

from app import groq_signal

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


def main():
    for name, text in TEST_CASES:
        print("=" * 70)
        print(f"INPUT: {name}")
        print(f"TEXT:  {text[:80]}{'...' if len(text) > 80 else ''}")
        result = groq_signal(text)
        print("OUTPUT:")
        print(json.dumps(result, indent=2))
        print()


if __name__ == "__main__":
    main()
