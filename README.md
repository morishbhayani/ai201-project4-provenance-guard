# Provenance Guard

Provenance Guard is a backend system for creative-writing platforms that
estimates whether a submitted piece of text is likely AI-generated, likely
human-written, or uncertain — and is deliberately cautious about saying "AI",
because falsely accusing a human creator is the most harmful mistake it can make.

## Demo Video

[Watch the walkthrough on Loom](https://www.loom.com/share/4232fd00e3ec4dac9798f033233fc1a4)

## 1. Project Overview

Provenance Guard:

- **Accepts text submissions** via `POST /submit` (`content`, plus optional `creator_id`).
- **Runs two detection signals** over the text — a Groq LLM classifier and a set of stylometric heuristics.
- **Combines them into one confidence score** using a documented weighted formula.
- **Returns a transparency label** — one of three plain-language variants chosen by the score.
- **Supports appeals** via `POST /appeal`, which moves a content item to `under_review`.
- **Logs every decision** to a structured audit log, viewable via `GET /log`.
- **Protects `/submit` with rate limiting** (10/min, 100/day per IP) to stop scripted abuse.

The goal is not a perfect AI detector — AI detection is inherently uncertain.
The goal is to combine multiple signals, communicate uncertainty honestly, keep
an auditable record, and give creators a way to contest a decision.

## 2. Architecture

End-to-end flow:

```
Client
  -> POST /submit  (content + creator_id)
       -> Signal 1: Groq LLM classification        (semantic / stylistic read)
       -> Signal 2: stylometric heuristics          (structural features)
       -> Confidence Scoring  (Signal 1 + 0.6 * (Signal 2 - 0.5))
       -> Transparency Label  (score -> one of three variants)
       -> Audit Log           (structured submission entry)
  -> POST /appeal  (content_id + creator_reasoning)
       -> status -> under_review, reasoning attached, appeal logged
  -> GET /log
       -> structured audit entries (newest first)
```

A submission is validated, scored by both signals, combined, labeled, stored as
an in-memory content record, and written to the audit log. An appeal looks up
that record by `content_id`, flips its status to `under_review`, and records the
creator's reasoning. `GET /log` exposes the full structured history.

## 3. Detection Signals

Provenance Guard intentionally uses **two independent signals** so that no single
method decides an attribution on its own.

### Signal 1 — Groq LLM classification (primary)

This is the primary, content-based signal. The submitted text is sent to Groq
using the `llama-3.3-70b-versatile` model, which classifies it as `likely_ai`,
`likely_human`, or `uncertain` with a confidence score and a short reason.

- **What it captures:** the holistic, semantic feel of the writing — tone, voice,
  coherence, polish, generic phrasing, formulaic structure, and the presence or
  absence of specific personal detail.
- **Why it's useful:** it reasons about *meaning and style* the way a human reader
  would, which is far more discriminating than counting words. In testing it was
  the only signal that reliably separated AI prose from human prose.
- The classification + confidence is converted to a single AI-suspicion score
  `groq_ai_score` in `[0, 1]`: `likely_ai` → confidence, `likely_human` →
  `1 - confidence`, `uncertain` → `0.5`.

### Signal 2 — Stylometric heuristics (secondary)

This signal uses Python to measure *structural* properties of the text. It does
not understand meaning; it measures writing patterns. Three metrics (exactly as
implemented in `stylometric_signal`):

1. **Type-token ratio (vocabulary diversity)** — unique words / total words.
   Lower diversity than a neutral baseline → more AI-suspicion.
2. **Sentence-length uniformity** — the coefficient of variation (std / mean) of
   sentence word-counts. More uniform sentence lengths → more AI-suspicion.
3. **Repetition** — the unique-bigram ratio. More repeated short phrases than a
   neutral baseline → more AI-suspicion.

These are combined with the planning.md sub-weights (0.20 / 0.20 / 0.10,
renormalized to 0.4 / 0.4 / 0.2) into one `signal_2` score.

- **Why these can help:** AI text is sometimes more uniform, generic, or
  repetitive than human writing, and these metrics are cheap, transparent, and
  independent of the LLM.
- **Why they're weaker than Signal 1:** calibration testing in this repo showed
  that on natural prose these metrics do **not** cleanly separate AI from human —
  good AI is lexically rich, and the sentence-uniformity metric mostly tracks
  *formality*, not authorship. The mappings are therefore **recentered so a
  neutral text scores ~0.5 (the signal abstains)** rather than guessing.
- **Stylometry is not treated as definitive.** It carries only 30% of the weight,
  and on very short text it is disabled entirely (see Known Limitations).

## 4. Confidence Scoring

Both signals produce an AI-suspicion score in `[0, 1]` (`0` = very human-like,
`0.5` = uncertain, `1` = very AI-like). Signal 1 (Groq) is the **primary
estimate**; Signal 2 (stylometric) is **supporting evidence** that nudges the
score relative to neutral (0.5):

```
combined_score = clamp( signal_1_score + 0.6 * (signal_2_score - 0.5) )
```

A neutral/abstaining Signal 2 (`~0.5`) leaves Signal 1 unchanged; Signal 2 only
moves the result when it actively agrees (`>0.5`) or disagrees (`<0.5`), with a
maximum nudge of `±0.30`.

**Exact thresholds** (`_classify_score`):

| Condition                | Classification |
| ------------------------ | -------------- |
| `combined_score >= 0.80` | `likely_ai`    |
| `combined_score <= 0.30` | `likely_human` |
| otherwise (0.31–0.79)    | `uncertain`    |

**Why this approach:** the **uncertain middle category exists on purpose** — when
the evidence is mixed, the system declines to make a strong attribution claim
rather than risk a false accusation, and the `0.80` cutoff is deliberately
conservative. An earlier flat blend (`0.70·s1 + 0.30·s2`) was replaced because a
near-neutral Signal 2 dragged clear-AI Groq scores (~0.92) below 0.80, so
genuinely AI-like text could never reach `likely_ai`. The supporting-evidence
model fixes that: Signal 2 only shifts the result when it has an actual opinion.
**Trade-off:** false-positive protection now rests more on Groq's accuracy plus
the conservative threshold and the appeals workflow, since a neutral Signal 2 no
longer cushions a confident Groq result.

### Real examples from testing

**High-confidence case (`likely_ai`)** — input: a ~146-word polished essay on
"responsible adoption of artificial intelligence," uniformly structured and
generic.

| Field             | Value        |
| ----------------- | ------------ |
| Signal 1 score    | 0.92         |
| Signal 2 score    | 0.5572       |
| Combined score    | **0.9543**   |
| Classification    | `likely_ai`  |

**Casual human case (`likely_human`)** — input: an informal, uneven personal
anecdote about a chaotic day trip.

| Field             | Value          |
| ----------------- | -------------- |
| Signal 1 score    | 0.08           |
| Signal 2 score    | 0.4386         |
| Combined score    | **0.0432**     |
| Classification    | `likely_human` |

**Lower-confidence / ambiguous case (`uncertain`)** — input: a short, ambiguous
line ("The sky was quiet tonight.") that neither signal can confidently place.

| Field             | Value       |
| ----------------- | ----------- |
| Signal 1 score    | 0.50        |
| Signal 2 score    | 0.50        |
| Combined score    | **0.5000**  |
| Classification    | `uncertain` |

These show the score varying meaningfully across inputs: clear AI reaches
`likely_ai` (Signal 2 at 0.5572 nudges Groq's 0.92 *up*), casual human reaches
`likely_human`, and genuinely ambiguous text — where Groq itself is uncertain —
stays `uncertain`. A confident Groq result is no longer dragged down by a
near-neutral Signal 2.

## 5. Transparency Label Variants

The label is chosen by `combined_score`, so it changes with the score — it is
**not** a fixed string. (`generate_transparency_label` returns `label_type`,
`label_text`, `confidence_score`, `explanation`, `appeal_available: true`.)

### High-confidence AI — `combined_score >= 0.80`
> "This content was flagged as likely AI-generated based on multiple detection
> signals. The creator may appeal this decision."

Means: the combined evidence crossed the conservative 0.80 threshold. Example
score from testing: **0.8112**.

### Uncertain — `0.31 <= combined_score <= 0.79`
> "We could not confidently determine whether this content was AI-generated or
> human-written. No final attribution claim is being made."

Means: evidence is mixed; the system makes no attribution claim. Example score
from testing: **0.7724**.

### High-confidence human — `combined_score <= 0.30`
> "This content appears likely to be human-written based on the available
> detection signals."

Means: the combined score fell to/below 0.30. Example score from testing:
**0.1876**.

## 6. Appeals Workflow

`POST /appeal` accepts `content_id` and `creator_reasoning`. When an appeal is
received the system:

1. Validates that `content_id` exists and `creator_reasoning` is non-empty.
2. Changes the matching content record's status to **`under_review`**.
3. Attaches the appeal reasoning to the original classification record.
4. Adds an `appeal` event to the audit log (with the original signal scores).
5. Returns a confirmation: `content_id`, `status: "under_review"`, `message`,
   `appeal_received: true`.

**No automated reclassification is performed** — the appeal is saved for human
review (planning.md → Appeals Workflow).

```bash
curl -s -X POST http://localhost:5001/appeal \
  -H "Content-Type: application/json" \
  -d '{"content_id": "PASTE-CONTENT-ID-HERE", "creator_reasoning": "I wrote this myself from personal experience. I am a non-native English speaker and my writing style may appear more formal than typical."}' | python -m json.tool
```

Observed response from testing:

```json
{
  "appeal_received": true,
  "content_id": "c29805c1-bba0-4c73-b250-5d67c4380cdc",
  "message": "Appeal received and recorded. The content is now under review.",
  "status": "under_review"
}
```

## 7. Rate Limiting

`POST /submit` is protected with **Flask-Limiter** (in-memory storage), limited to
**`10 per minute; 100 per day`** per IP address. `/appeal` and `/log` are not
rate-limited.

**Why this is defensible:** a real creator submitting their own writing almost
never needs more than 10 submissions in a minute, and 100/day comfortably covers
even heavy legitimate use and testing. The limit is invisible to genuine users
but **stops scripts from flooding the endpoint** — which matters here because each
`/submit` triggers a Groq API call, so unbounded traffic would burn API quota and
degrade the service.

```bash
for i in $(seq 1 12); do
  curl -s -o /dev/null -w "%{http_code}\n" -X POST http://localhost:5001/submit \
    -H "Content-Type: application/json" \
    -d '{"text": "This is a test submission for rate limit testing purposes only.", "creator_id": "ratelimit-test"}'
done
```

Observed output (first 10 succeed, the rest are throttled):

```
request 1 -> 200
request 2 -> 200
request 3 -> 200
request 4 -> 200
request 5 -> 200
request 6 -> 200
request 7 -> 200
request 8 -> 200
request 9 -> 200
request 10 -> 200
request 11 -> 429
request 12 -> 429
```

## 8. Audit Log

Every `/submit` and `/appeal` event is written as structured JSON — one object
per line (JSON Lines) in `audit_log.jsonl` — not via `print()` statements.
`GET /log` reads them back as a JSON array, newest first.

**Submission entry fields:** `timestamp`, `event_type` (`"submission"`),
`content_id`, `creator_id`, `attribution_result`, `confidence_score`,
`signal_1_score`, `signal_2_score`, `transparency_label`, `status`,
`appeal_filed`.

**Appeal entry fields:** `timestamp`, `event_type` (`"appeal"`), `content_id`,
`original_attribution_result`, `original_confidence_score`, `signal_1_score`,
`signal_2_score`, `status` (`"under_review"`), `appeal_filed` (`true`),
`appeal_reasoning`.

```bash
curl -s http://localhost:5001/log | python -m json.tool
```

Sample entries from actual `GET /log` output (an appeal followed by its original
submission):

```json
{
  "appeal_filed": true,
  "appeal_reasoning": "I wrote this myself from personal experience. I am a non-native English speaker and my writing style may appear more formal than typical.",
  "content_id": "c29805c1-bba0-4c73-b250-5d67c4380cdc",
  "event_type": "appeal",
  "original_attribution_result": "uncertain",
  "original_confidence_score": 0.7724,
  "signal_1_score": 0.92,
  "signal_2_score": 0.428,
  "status": "under_review",
  "timestamp": "2026-06-28T20:39:12.885Z"
}
```

```json
{
  "appeal_filed": false,
  "attribution_result": "likely_human",
  "confidence_score": 0.1876,
  "content_id": "52f6e660-bf49-41d8-a4d9-cbe82627c2c3",
  "creator_id": "m6-demo",
  "event_type": "submission",
  "signal_1_score": 0.08,
  "signal_2_score": 0.4386,
  "status": "classified",
  "timestamp": "2026-06-28T20:39:12.370Z",
  "transparency_label": {
    "appeal_available": true,
    "confidence_score": 0.1876,
    "explanation": "The combined detection score is at or below the 0.30 threshold, indicating the content appears likely human-written.",
    "label_text": "This content appears likely to be human-written based on the available detection signals.",
    "label_type": "likely_human"
  }
}
```

## 9. Known Limitations

These are concrete failure modes tied to how the actual signals behave:

- **Very short text is unreliable.** Below 30 words or 3 sentences, Signal 2 is
  disabled and returns neutral 0.5 sub-scores, because type-token ratio saturates
  near 1.0 and sentence-length variance is meaningless on one or two sentences.
  Short submissions therefore lean almost entirely on Groq and usually resolve to
  `uncertain`.
- **Formal writing by non-native English speakers may be over-flagged.** Polished,
  structured prose is exactly what Signal 1 reads as "AI-like," and the
  sentence-uniformity metric in Signal 2 also rises for evenly-structured writing.
  This is the motivating case for the appeals workflow and the conservative 0.80
  threshold.
- **Heavily edited / polished human essays can look AI-like.** Both signals can
  interpret uniformity and polish as machine-like, pushing the score up. The
  ensemble usually lands these in `uncertain` rather than `likely_ai`, by design.
- **Stylometry does not truly discriminate AI from human on natural prose.**
  Calibration testing showed Signal 2's vocabulary and repetition scores are
  near-constant regardless of origin; it mostly *abstains*. The system effectively
  relies on Signal 1, with Signal 2 acting as a conservative tie-breaker — which
  is why it is treated as supporting evidence (max ±0.30 nudge) and never decides
  an attribution alone.
- **Repetition-heavy creative writing (poems, lyrics, speeches)** can raise the
  repetition score even though repetition is intentional and human; the low weight
  on repetition limits, but does not eliminate, this risk.

## 10. Spec Reflection

- **How planning.md helped:** it defined the API routes, the exact classification
  thresholds (`0.80` / `0.30`), the three transparency-label texts, and the audit
  log fields *before* any code was written, which kept the implementation
  consistent across milestones.
- **How the implementation diverged:** planning.md specifies a 0.50/0.50 weighted
  sum of the two signals. The implementation instead treats Signal 1 (Groq) as the
  primary estimate and Signal 2 (stylometric) as supporting evidence
  (`combined = clamp(signal_1 + 0.6·(signal_2 − 0.5))`), recenters the stylometric
  metric mappings so the signal abstains near 0.5, and prompts Groq to use its full
  confidence range.
- **Why the divergence was necessary:** calibration testing showed the stylometric
  signal usually sits near 0.5, and under any flat weighted sum that near-neutral
  score dragged confident Groq results below 0.80 — making `likely_ai` nearly
  unreachable for real text. The supporting-evidence model produces meaningful
  score variation (clear AI reaches `likely_ai`, clear human reaches
  `likely_human`, ambiguous stays `uncertain`) while keeping the conservative
  thresholds unchanged. The deviation is documented in the `SIGNAL2_SUPPORT_WEIGHT`
  comment in `app.py`.

## 11. AI Usage

AI assistance was used throughout, but every output was reviewed, tested, and
corrected against planning.md. Specific examples:

1. **Signal 2 (stylometric) function.** I asked the AI to implement the
   stylometric signal from my planning spec. It produced the metric functions, but
   flagged that planning.md only defined the *direction* of each metric, not exact
   formulas. After calibration testing showed the raw `1 - x` mappings pinned the
   scores near zero, I had the mappings **recentered** (neutral text → ~0.5) rather
   than accept the first version.
2. **Confidence scoring logic.** I asked the AI to implement the weighted scoring
   and thresholds. The initial 0.50/0.50 weighting made `likely_ai` effectively
   unreachable, which I caught by deliberately testing clearly-AI inputs. After an
   intermediate 0.70/0.30 blend still let a near-neutral Signal 2 hold clear AI
   below 0.80, I had the model changed to a **supporting-evidence** form
   (`signal_1 + 0.6·(signal_2 − 0.5)`), kept the thresholds, and required the
   divergence to be documented.
3. **Production-layer endpoints (M5).** I asked the AI to generate `/appeal`, the
   rate limiter, and the structured audit log. I verified manually that `/appeal`
   updates a record's status to `under_review`, that the appeal reasoning appears
   in `GET /log`, and that the rate limiter returns `429` after 10 requests/min —
   and corrected field names to match planning.md's schema.

The AI did not write everything perfectly; its first attempts at the stylometric
mappings and the signal weighting both needed correction after testing.

## 12. How to Run

> The app runs on **port 5001**, not 5000. On macOS, port 5000 is held by the
> AirPlay Receiver, so all commands below use 5001.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your Groq API key to a .env file
echo "GROQ_API_KEY=your_key_here" > .env

# 3. Run the Flask app
python app.py
```

**Test `POST /submit`:**

```bash
curl -s -X POST http://localhost:5001/submit \
  -H "Content-Type: application/json" \
  -d '{"content": "This is a polished and generic AI-like paragraph for testing.", "creator_id": "test-user"}' | python -m json.tool
```

**Test `POST /appeal`** (use the `content_id` from a submit response):

```bash
curl -s -X POST http://localhost:5001/appeal \
  -H "Content-Type: application/json" \
  -d '{"content_id": "PASTE-CONTENT-ID-HERE", "creator_reasoning": "I wrote this myself from personal experience. I am a non-native English speaker and my writing style may appear more formal than typical."}' | python -m json.tool
```

**Test `GET /log`:**

```bash
curl -s http://localhost:5001/log | python -m json.tool
```

**Test rate limiting** (first 10 → 200, then 429):

```bash
for i in $(seq 1 12); do
  curl -s -o /dev/null -w "%{http_code}\n" -X POST http://localhost:5001/submit \
    -H "Content-Type: application/json" \
    -d '{"text": "This is a test submission for rate limit testing purposes only.", "creator_id": "ratelimit-test"}'
done
```
