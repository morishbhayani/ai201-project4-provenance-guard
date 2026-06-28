# Provenance Guard Planning

## Project Overview

Provenance Guard is a backend system for creative writing platforms. It accepts a submitted piece of text, analyzes whether it appears likely AI-generated, likely human-written, or uncertain, and returns a confidence score with a transparency label.

The goal is not to build a perfect AI detector. AI detection is uncertain, and false positives can hurt real creators. The system is designed to combine multiple signals, communicate uncertainty clearly, keep a structured audit log, and allow creators to appeal a decision.

---

## Architecture

A single text submission moves through the system in this order:

1. A creator submits text to the `POST /submit` endpoint.
2. The Flask API validates the request and checks that `creator_id` and `content` are present.
3. The rate limiter checks whether the request should be allowed.
4. If allowed, the text enters the detection pipeline.
5. The detection pipeline runs multiple signals:

   * Groq LLM classification
   * Stylometric heuristics
6. The scoring component combines the signal scores into one final confidence score.
7. The classification component converts the score into one of three results:

   * `likely_ai`
   * `likely_human`
   * `uncertain`
8. The transparency label component chooses the correct user-facing label.
9. The audit log records the full decision, including signal scores and status.
10. The API returns the result, confidence score, transparency label, signal details, and content ID.

### Architecture Diagram

```text
Creator submits text
        |
        v
POST /submit endpoint
        |
        v
Request validation
        |
        v
Rate limiter
        |
        v
Detection pipeline
   |                     |
   v                     v
Groq LLM signal     Stylometric heuristics
   |                     |
   v                     v
Groq AI score       Structural AI scores
        \             /
         \           /
          v         v
      Confidence scoring
              |
              v
      Final classification
 likely_ai / likely_human / uncertain
              |
              v
      Transparency label
              |
              v
      Audit log
              |
              v
      API response
```

---

## Submission Flow

When a creator submits text, the system first checks whether the request is valid. A valid request must include a `creator_id` and the actual `content`.

The request then passes through rate limiting. This prevents one user or attacker from flooding the system with too many submissions.

After that, the content is sent to the detection pipeline. The pipeline does not rely on one method. It uses both an LLM-based signal and structural writing metrics.

The signals are converted into AI-suspicion scores between `0` and `1`.

* `0.00` means strongly human-like.
* `0.50` means uncertain.
* `1.00` means strongly AI-like.

The scores are combined into a final AI score. That score is then mapped to a final classification. The result is returned to the user and saved in the audit log.

---

## Detection Signals

Provenance Guard uses two distinct detection signals. These signals are different because one looks at meaning and style holistically, while the other looks at measurable writing structure.

---

### Signal 1: Groq LLM Classification

This signal sends the submitted text to Groq using the `llama-3.3-70b-versatile` model. The model is asked to classify the text as:

* `likely_ai`
* `likely_human`
* `uncertain`

It also returns a confidence score and a short explanation.

#### What it measures

This signal measures the overall style, tone, coherence, and feel of the writing. It can notice things like:

* overly polished wording
* generic phrasing
* neutral or diplomatic tone
* repetitive structure
* lack of specific personal detail
* formulaic paragraph flow

#### Why this may differ between human and AI writing

AI-generated writing often sounds smooth, balanced, and generic. It may avoid strong opinions, unusual details, or messy human phrasing. Human writing is often more specific, uneven, personal, or stylistically inconsistent.

#### Blind spot

The LLM is not ground truth. A skilled human writer may sound polished and AI-like. AI can also be prompted to sound casual, personal, or imperfect. Because of this, Groq is used as one signal, not as the final answer.

---

### Signal 2: Stylometric Heuristics

This signal uses Python to calculate structural features of the text. It does not understand meaning. It measures writing patterns.

The stylometric signal includes:

1. Vocabulary diversity
2. Sentence length variance
3. Repetition score

---

#### 2.1 Vocabulary Diversity

Vocabulary diversity checks the ratio of unique words to total words.

Example:

```text
vocabulary_diversity = unique_words / total_words
```

A lower diversity score can suggest more repetitive or formulaic writing.

##### What it measures

It measures how varied the word choice is.

##### Why this may differ between human and AI writing

AI-generated text can sometimes reuse common, safe, or generic wording. Human writing may include more specific or uneven word choices.

##### Blind spot

Short text can make this score unreliable. Simple human writing may naturally have low vocabulary diversity. Also, AI can be prompted to use more varied vocabulary.

---

#### 2.2 Sentence Length Variance

Sentence length variance checks whether the sentences are very similar in length or more uneven.

Example:

```text
Sentence lengths: 12, 13, 12, 14
```

This is very uniform.

```text
Sentence lengths: 4, 22, 9, 31
```

This is more varied.

##### What it measures

It measures how much sentence lengths change across the text.

##### Why this may differ between human and AI writing

AI writing often has smooth and balanced sentence structure. Human writing can be more uneven, with short and long sentences mixed together.

##### Blind spot

Some human writers naturally write clean, balanced sentences. Some AI writing can be prompted to use uneven sentence lengths. Very short content may not have enough sentences for this metric to work well.

---

#### 2.3 Repetition Score

Repetition score checks repeated words or repeated short phrases.

##### What it measures

It measures whether the same words or phrases appear too often.

##### Why this may differ between human and AI writing

AI-generated text can sometimes repeat ideas or phrases in a polished way. Repetition can be a sign of formulaic generation.

##### Blind spot

Repetition is not always bad. Poems, speeches, songs, and creative writing may intentionally repeat words or phrases. This means repetition alone should never decide the final result.

---

## Scoring Design

Each signal is converted into an AI-suspicion score from `0` to `1`.

```text
0.00 = very human-like
0.50 = uncertain
1.00 = very AI-like
```

### Original design (weighted sum)

The original plan combined the signals with a flat weighted sum:

```text
final_ai_score =
0.50 * groq_ai_score
+ 0.20 * vocabulary_ai_score
+ 0.20 * sentence_uniformity_ai_score
+ 0.10 * repetition_ai_score
```

### Implemented model (supersedes the weighted sum)

> The implemented formula below supersedes the weighted-sum above and any
> weighted-sum worked examples later in this document. Thresholds are unchanged.

Calibration testing showed that the stylometric signal does **not** reliably
discriminate AI from human on natural prose — it usually sits near `0.50`
(abstaining). Under a flat weighted sum, a near-neutral Signal 2 dragged a
clear-AI Groq score (e.g. `0.92`) below the `0.80` threshold, so genuinely
AI-like text could never reach `likely_ai`.

The system therefore treats **Signal 1 (Groq) as the primary estimate** and
**Signal 2 (stylometry) as supporting evidence** that nudges the score up or
down relative to neutral:

```text
combined_score = clamp_0_1(
    groq_ai_score + 0.6 * (stylometric_signal_score - 0.5)
)
```

- A neutral/abstaining Signal 2 (`~0.5`) leaves Signal 1 unchanged (no penalty).
- Signal 2 only moves the result when it actively agrees (`>0.5`) or disagrees
  (`<0.5`), with a maximum nudge of `±0.30` (= `0.5 * 0.6`).
- `stylometric_signal_score` is the renormalized aggregate of the three
  stylometric metrics (vocabulary `0.20`, sentence uniformity `0.20`,
  repetition `0.10`, renormalized to sum to 1).

Groq is the primary signal because, in testing, it was the only one that
reliably evaluates higher-level style and meaning. The stylometric signals
provide independent structural evidence but are treated as supporting, not
decisive. This still uses multiple documented signals (the ensemble stretch
feature).

**Trade-off:** because a near-neutral Signal 2 no longer cushions a confident
Groq result, false-positive protection now rests on Groq's accuracy plus the
conservative `0.80` threshold and the appeals workflow.

---

## Classification Thresholds

The system uses conservative thresholds because falsely labeling a human creator as AI-generated is harmful.

```text
final_ai_score >= 0.80 → likely_ai
final_ai_score <= 0.30 → likely_human
otherwise → uncertain
```

This means the system only labels content as likely AI when the evidence is strong. Mixed cases are labeled as uncertain instead of forcing a decision.

---

## Transparency Labels

The system will return one of three transparency labels.

| Result                | Label Text                                                                                                                             |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| High-confidence AI    | "This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision."           |
| High-confidence human | "This content appears likely to be human-written based on the available detection signals."                                            |
| Uncertain             | "We could not confidently determine whether this content was AI-generated or human-written. No final attribution claim is being made." |

The label is meant for readers, not just developers. It should explain the result in plain language and avoid pretending that AI detection is perfect.

---

## Appeals Workflow

If a creator disagrees with a classification, they can submit an appeal through the `POST /appeal` endpoint.

The appeal request should include:

* `content_id`
* `creator_id`
* `reason`

When an appeal is submitted:

1. The API validates the appeal request.
2. The system finds the original decision.
3. The creator's reason is saved.
4. The content status is updated to `under_review`.
5. The appeal is written to the audit log.
6. The API returns confirmation that the appeal was submitted.

Automated re-classification is not required. The purpose of the appeal workflow is to give creators a path to contest a decision.

### Appeal Flow Diagram

```text
Creator submits appeal
        |
        v
POST /appeal endpoint
        |
        v
Validate content_id, creator_id, and reason
        |
        v
Find original decision
        |
        v
Attach appeal reason
        |
        v
Update status to under_review
        |
        v
Write appeal event to audit log
        |
        v
Return appeal confirmation
```

---

## Rate Limiting Plan

The `POST /submit` endpoint will be rate limited.

Chosen limit:

```text
10 submissions per minute per IP address
```

Reasoning:

A normal creator is unlikely to submit more than 10 pieces of writing in one minute. This limit still allows normal testing and typical platform use, but it slows down spam or automated abuse.

The appeal endpoint can have a lighter limit, such as:

```text
5 appeals per minute per IP address
```

This prevents repeated appeal spam while still allowing creators to contest decisions.

---

## Audit Log Plan

Every attribution decision will be saved in a structured audit log.

Each submission log entry should include:

* `content_id`
* `creator_id`
* timestamp
* final result
* confidence score
* signal scores
* transparency label
* status

Example decision log:

```json
{
  "event_type": "classification",
  "content_id": "abc123",
  "creator_id": "user123",
  "result": "likely_ai",
  "confidence": 0.86,
  "signals": {
    "groq_ai_score": 0.88,
    "vocabulary_ai_score": 0.72,
    "sentence_uniformity_ai_score": 0.81,
    "repetition_ai_score": 0.67
  },
  "label": "This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision.",
  "status": "classified",
  "timestamp": "2026-06-27T12:00:00Z"
}
```

Each appeal log entry should include:

* `event_type`
* `content_id`
* `creator_id`
* appeal reason
* updated status
* timestamp

Example appeal log:

```json
{
  "event_type": "appeal",
  "content_id": "abc123",
  "creator_id": "user123",
  "reason": "I wrote this myself and can provide drafts.",
  "status": "under_review",
  "timestamp": "2026-06-27T12:10:00Z"
}
```

The audit log creates a clear history of what the system decided, why it decided it, and whether the creator appealed.

---

## API Endpoints

### `POST /submit`

Accepts a creator's text and returns an attribution result.

Expected request:

```json
{
  "creator_id": "user123",
  "content": "The submitted creative text goes here."
}
```

Expected response:

```json
{
  "content_id": "abc123",
  "result": "likely_ai",
  "confidence": 0.86,
  "label": "This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision.",
  "signals": {
    "groq_ai_score": 0.88,
    "vocabulary_ai_score": 0.72,
    "sentence_uniformity_ai_score": 0.81,
    "repetition_ai_score": 0.67
  },
  "status": "classified"
}
```

---

### `POST /appeal`

Allows a creator to contest a classification.

Expected request:

```json
{
  "content_id": "abc123",
  "creator_id": "user123",
  "reason": "I wrote this myself and can provide earlier drafts."
}
```

Expected response:

```json
{
  "content_id": "abc123",
  "status": "under_review",
  "message": "Appeal submitted successfully."
}
```

---

### `GET /log`

Returns the structured audit log.

This endpoint is useful for showing graders that decisions and appeals are being recorded.

---

## File Plan

The project will use this structure:

```text
ai201-project4-provenance-guard/
│
├── app.py
├── detector.py
├── audit.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── planning.md
```

### `app.py`

Contains the Flask app, API routes, rate limiting, and request validation.

### `detector.py`

Contains the Groq call, stylometric heuristic calculations, weighted scoring, classification thresholds, and label selection.

### `audit.py`

Contains helper functions for saving and reading audit log entries.

### `README.md`

Explains how to run the project, how the API works, what signals are used, what the labels say, how appeals work, and shows audit log examples.

### `planning.md`

Contains the architecture, design decisions, signal reasoning, scoring approach, appeal flow, and audit log plan.

---

## Implementation Order

1. Create the project files.
2. Set up Flask.
3. Add `/submit` endpoint with sample response.
4. Add stylometric heuristic functions.
5. Add Groq LLM classification.
6. Combine the scores into a final confidence score.
7. Add transparency label selection.
8. Add audit logging.
9. Add `/appeal` endpoint.
10. Add `/log` endpoint.
11. Add Flask-Limiter rate limiting.
12. Test with at least 3 examples.
13. Update README with final documentation and sample outputs.

---

## Testing Plan

The system will be tested with at least three types of content:

1. AI-generated sample text
   Expected result: `likely_ai` or `uncertain` if the evidence is mixed.

2. Human-written sample text
   Expected result: `likely_human` or `uncertain` if the evidence is mixed.

3. Very short or ambiguous text
   Expected result: `uncertain`.

The goal is not perfect accuracy. The goal is to show that the system produces meaningful confidence scores and uses uncertainty when the evidence is not strong.

---

## Stretch Feature Plan: Ensemble Detection

The system will use more than two detection signals:

1. Groq LLM score
2. Vocabulary diversity score
3. Sentence length uniformity score
4. Repetition score

These are combined through a documented weighted scoring approach. This supports the ensemble detection stretch feature.

The final weighted formula is:

```text
final_ai_score =
0.50 * groq_ai_score
+ 0.20 * vocabulary_ai_score
+ 0.20 * sentence_uniformity_ai_score
+ 0.10 * repetition_ai_score
```

The system will document each score in the API response and audit log so the decision is transparent.

## False Positive Scenario

A false positive happens when the system labels a human-written submission as likely AI-generated. This is the most harmful mistake for this project because a creator could lose trust, credit, or reputation for work they actually made.

To reduce this risk, Provenance Guard uses conservative classification thresholds. The system does not label content as `likely_ai` unless the final AI score is at least `0.80`. If the evidence is mixed, the system returns `uncertain` instead of forcing an accusation.

Example scenario:

A human writer submits a polished short essay. The Groq LLM signal may classify the text as AI-like because the writing is smooth, neutral, and well structured. However, the stylometric signals may show higher vocabulary diversity, less repetition, or more sentence variation. In that case, the final weighted score may fall into the uncertain range.

For example:

```text
Groq AI score: 0.78
Vocabulary AI score: 0.42
Sentence uniformity AI score: 0.55
Repetition AI score: 0.35

Final AI score:
0.50 * 0.78
+ 0.20 * 0.42
+ 0.20 * 0.55
+ 0.10 * 0.35
= 0.619
```

Because `0.619` is below the `likely_ai` threshold of `0.80`, the system returns `uncertain`.

The uncertainty label says:

"We could not confidently determine whether this content was AI-generated or human-written. No final attribution claim is being made."

If the system still classifies the content as `likely_ai` and the creator disagrees, the creator can submit an appeal through the `POST /appeal` endpoint. The appeal captures the creator's reasoning, links the appeal to the original decision, updates the content status to `under_review`, and writes the appeal event to the audit log.

This design reflects the idea that falsely accusing a human creator is worse than missing some AI-generated content. The system therefore prioritizes caution, transparency, and appealability over aggressive detection.

## API Surface

This section defines the API contract before implementation. Each endpoint has a clear purpose, expected request body, and expected response body.

---

### 1. `POST /submit`

The `POST /submit` endpoint accepts a creator's text submission and returns an attribution result.

#### Purpose

This endpoint is used when a creator submits a piece of text for provenance analysis. The system runs the text through the detection pipeline, calculates signal scores, produces a final classification, creates a transparency label, writes the decision to the audit log, and returns the result.

#### Request Body

```json
{
  "creator_id": "user123",
  "content": "The submitted poem, story excerpt, or blog post goes here."
}
```

#### Required Fields

| Field        | Type   | Description                              |
| ------------ | ------ | ---------------------------------------- |
| `creator_id` | string | ID of the creator submitting the content |
| `content`    | string | Text content to analyze                  |

#### Success Response

```json
{
  "content_id": "abc123",
  "creator_id": "user123",
  "result": "likely_ai",
  "confidence": 0.86,
  "label": "This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision.",
  "signals": {
    "groq_ai_score": 0.88,
    "vocabulary_ai_score": 0.72,
    "sentence_uniformity_ai_score": 0.81,
    "repetition_ai_score": 0.67
  },
  "status": "classified"
}
```

#### Possible Results

| Result         | Meaning                                                                       |
| -------------- | ----------------------------------------------------------------------------- |
| `likely_ai`    | The system found strong evidence that the text may be AI-generated            |
| `likely_human` | The system found strong evidence that the text may be human-written           |
| `uncertain`    | The system does not have enough confidence to make a strong attribution claim |

#### Error Response

If required fields are missing:

```json
{
  "error": "creator_id and content are required"
}
```

---

### 2. `POST /appeal`

The `POST /appeal` endpoint allows a creator to contest a classification.

#### Purpose

This endpoint is used when a creator disagrees with the attribution result. The system records the creator's reason, links the appeal to the original content decision, updates the content status to `under_review`, and writes the appeal event to the audit log.

#### Request Body

```json
{
  "content_id": "abc123",
  "creator_id": "user123",
  "reason": "I wrote this myself and can provide earlier drafts."
}
```

#### Required Fields

| Field        | Type   | Description                                                            |
| ------------ | ------ | ---------------------------------------------------------------------- |
| `content_id` | string | ID of the content being appealed                                       |
| `creator_id` | string | ID of the creator submitting the appeal                                |
| `reason`     | string | Creator's explanation for why they believe the classification is wrong |

#### Success Response

```json
{
  "content_id": "abc123",
  "creator_id": "user123",
  "status": "under_review",
  "message": "Appeal submitted successfully."
}
```

#### Error Response

If required fields are missing:

```json
{
  "error": "content_id, creator_id, and reason are required"
}
```

If the content ID does not exist:

```json
{
  "error": "content_id not found"
}
```

---

### 3. `GET /log`

The `GET /log` endpoint returns the structured audit log.

#### Purpose

This endpoint is used to inspect previous classification and appeal events. It helps show that every attribution decision and appeal is recorded with the relevant details.

#### Request Body

No request body is required.

#### Success Response

```json
[
  {
    "event_type": "classification",
    "content_id": "abc123",
    "creator_id": "user123",
    "result": "likely_ai",
    "confidence": 0.86,
    "signals": {
      "groq_ai_score": 0.88,
      "vocabulary_ai_score": 0.72,
      "sentence_uniformity_ai_score": 0.81,
      "repetition_ai_score": 0.67
    },
    "label": "This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision.",
    "status": "classified",
    "timestamp": "2026-06-27T12:00:00Z"
  },
  {
    "event_type": "appeal",
    "content_id": "abc123",
    "creator_id": "user123",
    "reason": "I wrote this myself and can provide earlier drafts.",
    "status": "under_review",
    "timestamp": "2026-06-27T12:05:00Z"
  }
]
```

---

## API Summary

| Endpoint  | Method | Purpose                                       |
| --------- | ------ | --------------------------------------------- |
| `/submit` | POST   | Submit text for AI/human attribution analysis |
| `/appeal` | POST   | Allow a creator to appeal a classification    |
| `/log`    | GET    | Return structured audit log entries           |

These endpoints connect the full system flow: submission, detection, scoring, labeling, audit logging, and appeals.

### Submission Flow Diagram

```text
POST /submit
  |
  | raw text + creator_id
  v
Request Validation
  |
  | validated content
  v
Rate Limiter
  |
  | allowed request
  v
Detection Pipeline
  |
  | raw text
  v
Groq LLM Signal
  |
  | groq classification + groq_ai_score
  v
Stylometric Heuristic Signal
  |
  | vocabulary score + sentence uniformity score + repetition score
  v
Confidence Scoring
  |
  | combined final_ai_score
  v
Classification
  |
  | likely_ai / likely_human / uncertain
  v
Transparency Label
  |
  | label text + confidence score
  v
Audit Log
  |
  | saved decision record
  v
API Response
  |
  | content_id + result + confidence + label + signal scores + status
  v
Creator receives result
```

### Appeal Flow Diagram

```text
POST /appeal
  |
  | content_id + creator_id + appeal reason
  v
Request Validation
  |
  | validated appeal data
  v
Find Original Decision
  |
  | matching content record
  v
Status Update
  |
  | status changed to under_review
  v
Audit Log
  |
  | saved appeal record + original content_id
  v
API Response
  |
  | content_id + status + confirmation message
  v
Creator receives appeal confirmation
```
1. Detection Signals

Provenance Guard uses multiple detection signals instead of relying on one method. The system combines an LLM-based signal with stylometric heuristics. These signals are distinct because the LLM signal looks at higher-level style and meaning, while the stylometric signals measure structural writing patterns.

Each signal produces an AI-suspicion score between 0 and 1.

0.00 = very human-like
0.50 = uncertain or mixed evidence
1.00 = very AI-like
Signal 1: Groq LLM Classification

The first signal sends the submitted text to Groq using the llama-3.3-70b-versatile model. The model is prompted to classify the text as:

likely_ai
likely_human
uncertain

It also returns a confidence score and a short explanation.

What it measures

This signal measures the overall style, tone, coherence, and semantic feel of the writing. It can notice patterns such as:

overly polished wording
generic phrasing
neutral or diplomatic tone
formulaic paragraph structure
lack of specific personal detail
repetitive explanation style
Output format

The Groq signal returns a classification and confidence.

Example:

{
  "classification": "likely_ai",
  "confidence": 0.84,
  "reason": "The text is highly polished, generic, and structurally uniform."
}

The system converts that into groq_ai_score.

If Groq says likely_ai with confidence 0.84:
groq_ai_score = 0.84

If Groq says likely_human with confidence 0.84:
groq_ai_score = 0.16

If Groq says uncertain:
groq_ai_score = 0.50
Blind spot

Groq is not ground truth. A skilled human writer may sound polished and AI-like. AI-generated text can also be prompted to sound messy, personal, or emotional. Because of this, the Groq signal is only one part of the final decision.

Signal 2: Vocabulary Diversity

Vocabulary diversity measures how many unique words appear compared to the total number of words.

type_token_ratio = unique_words / total_words
What it measures

It measures how varied the word choice is.

Why it may differ between AI and human writing

AI-generated text can sometimes reuse safe, common, or generic wording. Human writing may include more specific, uneven, or unusual word choices.

Output format

The system converts vocabulary diversity into vocabulary_ai_score, a number from 0 to 1.

A lower vocabulary diversity score increases AI suspicion.

Example:

{
  "type_token_ratio": 0.42,
  "vocabulary_ai_score": 0.70
}
Blind spot

Short text can make this score unreliable. A simple human-written paragraph may naturally have low vocabulary diversity. AI can also be prompted to use more varied vocabulary.

Signal 3: Sentence Length Uniformity

Sentence length uniformity measures whether sentences are very similar in length.

What it measures

It checks the variation in sentence lengths across the submission.

Example of uniform sentence lengths:

12 words, 13 words, 12 words, 14 words

Example of varied sentence lengths:

5 words, 24 words, 9 words, 31 words
Why it may differ between AI and human writing

AI writing often has smooth and balanced sentence structure. Human writing can be more uneven, mixing short and long sentences more naturally.

Output format

The system returns sentence_uniformity_ai_score, a number from 0 to 1.

Higher uniformity means higher AI suspicion.

Example:

{
  "sentence_length_variance": 3.1,
  "sentence_uniformity_ai_score": 0.78
}
Blind spot

Some human writers naturally write clean, balanced sentences. Some AI-generated text can be prompted to use varied sentence lengths. Very short submissions may not have enough sentences for this metric to be reliable.

Signal 4: Repetition Score

Repetition score measures repeated words or repeated short phrases.

What it measures

It checks whether the text repeats the same words or phrases too often.

Why it may differ between AI and human writing

AI-generated text can sometimes repeat similar ideas or phrases in a polished way. Repetition may suggest formulaic generation.

Output format

The system returns repetition_ai_score, a number from 0 to 1.

Higher repetition means higher AI suspicion.

Example:

{
  "repetition_ai_score": 0.64
}
Blind spot

Repetition is common in poetry, speeches, songs, and creative writing. A poem with intentional repetition should not automatically be treated as AI-generated. This signal must be combined with other signals.

Signal Combination

NOTE: This was the original weighted-sum plan. The implemented model (see
"Scoring Design → Implemented model") supersedes it: Signal 1 (Groq) is the
primary estimate and Signal 2 is supporting evidence. Original plan:

final_ai_score =
0.50 * groq_ai_score
+ 0.20 * vocabulary_ai_score
+ 0.20 * sentence_uniformity_ai_score
+ 0.10 * repetition_ai_score

Implemented model:

combined_score = clamp_0_1( groq_ai_score + 0.6 * (stylometric_signal_score - 0.5) )

Groq is the primary signal because it captures higher-level semantic and
stylistic patterns; the stylometric signal is supporting evidence that only
moves the result when it actively agrees or disagrees (a neutral Signal 2 leaves
Signal 1 unchanged). This still uses more than two documented signals (the
ensemble detection stretch feature).

2. Uncertainty Representation

The confidence score represents how strongly the system believes the text belongs to the final classification.

The system uses final_ai_score as the main internal score.

0.00 = strongly human-like
0.50 = mixed or uncertain evidence
1.00 = strongly AI-like

A score around 0.60 means the text has some AI-like signals, but not enough evidence to confidently label it as AI-generated. In this system, 0.60 should usually result in uncertain.

This is intentional because false positives are harmful. It is worse to wrongly accuse a human writer than to admit uncertainty.

Classification Thresholds
final_ai_score >= 0.80 → likely_ai
final_ai_score <= 0.30 → likely_human
0.31 to 0.79 → uncertain

These thresholds are conservative. The system only labels text as likely_ai when the score is high enough. If the evidence is mixed, the system returns uncertain.

Example
Groq AI score: 0.78
Vocabulary AI score: 0.42
Sentence uniformity AI score: 0.55
Repetition AI score: 0.35

Final AI score:
0.50 * 0.78
+ 0.20 * 0.42
+ 0.20 * 0.55
+ 0.10 * 0.35
= 0.619

Since 0.619 is below the likely_ai threshold of 0.80, the result is:

uncertain
3. Transparency Label Design

The transparency label is the text that would be shown to readers on the platform. It must be plain language and should not pretend that AI detection is perfect.

Result	Exact Label Text
High-confidence AI	"This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision."
High-confidence human	"This content appears likely to be human-written based on the available detection signals."
Uncertain	"We could not confidently determine whether this content was AI-generated or human-written. No final attribution claim is being made."

The uncertain label is especially important because the system should not force a strong attribution claim when the evidence is mixed.

4. Appeals Workflow

A creator can submit an appeal if they disagree with the classification.

Who can submit an appeal?

The creator who submitted the original content can submit an appeal using the content_id and their creator_id.

What information does the creator provide?

The creator must provide:

content_id
creator_id
reason

Example appeal request:

{
  "content_id": "abc123",
  "creator_id": "user123",
  "reason": "I wrote this myself and can provide earlier drafts."
}
What does the system do when an appeal is received?

When the system receives an appeal:

It validates that content_id, creator_id, and reason are present.
It checks whether the original content decision exists.
It saves the creator's appeal reason.
It updates the content status to under_review.
It writes an appeal event to the audit log.
It returns a confirmation response.

The system does not automatically accept or reject the appeal. Automated re-classification is not required. The appeal is saved for future human review.

Appeal Response
{
  "content_id": "abc123",
  "creator_id": "user123",
  "status": "under_review",
  "message": "Appeal submitted successfully."
}
What would a human reviewer see?

A human reviewer would see:

original content ID
creator ID
original classification
original confidence score
signal scores used in the original decision
transparency label shown
appeal reason from the creator
status: under_review
timestamps for the original decision and appeal

This gives the reviewer enough context to understand why the system made the decision and why the creator is challenging it.

5. Anticipated Edge Cases
Edge Case 1: Poetry with repetition

A poem may intentionally repeat simple words or phrases for rhythm or emotional effect.

Example:

I waited by the door.
I waited in the rain.
I waited for your voice.
I waited again.

The repetition score may mark this as AI-like because repeated phrases appear often. However, repetition is normal in poetry. The system may handle this poorly if it treats repetition as suspicious without considering genre.

Mitigation: repetition has only 10% weight, and mixed evidence should produce uncertain instead of likely_ai.

Edge Case 2: Polished human essay

A strong human writer may write a clean, balanced, neutral essay with few grammar mistakes and smooth structure.

The Groq signal may classify it as AI-like because it sounds polished and generic. Sentence length uniformity may also increase AI suspicion.

Mitigation: the system uses conservative thresholds. A polished human essay should often fall into uncertain unless multiple signals strongly agree.

Edge Case 3: Very short submissions

Short text may not contain enough evidence for reliable analysis.

Example:

The sky was quiet tonight.

Vocabulary diversity, sentence variance, and repetition are not meaningful with only one sentence.

Mitigation: very short submissions should be pushed toward uncertain because the system does not have enough evidence.

Edge Case 4: AI text prompted to sound human

AI-generated text can be prompted to include spelling mistakes, personal details, uneven sentences, or casual phrasing.

This may fool both the Groq signal and the stylometric signal.

Mitigation: the system does not claim perfect detection. It logs signal scores, provides confidence, and allows appeals.

API Surface
POST /submit

Accepts a creator's text and returns an attribution result.

Request:

{
  "creator_id": "user123",
  "content": "The submitted creative text goes here."
}

Response:

{
  "content_id": "abc123",
  "creator_id": "user123",
  "result": "likely_ai",
  "confidence": 0.86,
  "label": "This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision.",
  "signals": {
    "groq_ai_score": 0.88,
    "vocabulary_ai_score": 0.72,
    "sentence_uniformity_ai_score": 0.81,
    "repetition_ai_score": 0.67
  },
  "status": "classified"
}
POST /appeal

Allows a creator to contest a classification.

Request:

{
  "content_id": "abc123",
  "creator_id": "user123",
  "reason": "I wrote this myself and can provide earlier drafts."
}

Response:

{
  "content_id": "abc123",
  "creator_id": "user123",
  "status": "under_review",
  "message": "Appeal submitted successfully."
}
GET /log

Returns the structured audit log.

Response:

[
  {
    "event_type": "classification",
    "content_id": "abc123",
    "creator_id": "user123",
    "result": "likely_ai",
    "confidence": 0.86,
    "signals": {
      "groq_ai_score": 0.88,
      "vocabulary_ai_score": 0.72,
      "sentence_uniformity_ai_score": 0.81,
      "repetition_ai_score": 0.67
    },
    "label": "This content was flagged as likely AI-generated based on multiple detection signals. The creator may appeal this decision.",
    "status": "classified",
    "timestamp": "2026-06-27T12:00:00Z"
  }
]
Rate Limiting Plan

The POST /submit endpoint will be rate limited to:

10 submissions per minute per IP address

Reasoning:

A normal creator is unlikely to submit more than 10 pieces of writing in one minute. This still allows testing and typical platform use, while slowing down spam or automated abuse.

The POST /appeal endpoint will be limited to:

5 appeals per minute per IP address

Reasoning:

Appeals should be allowed, but repeated appeal spam should be limited.

Audit Log Plan

Every classification and appeal will be written to a structured audit log.

A classification log entry includes:

event type
content ID
creator ID
result
confidence score
signal scores
label text
status
timestamp

An appeal log entry includes:

event type
content ID
creator ID
appeal reason
updated status
timestamp

This gives the system traceability for every decision and appeal.

Implementation Order
Create Flask app structure.
Add /submit endpoint.
Add stylometric heuristic functions.
Add Groq LLM classification.
Combine scores with weighted formula.
Add transparency labels.
Add audit logging.
Add /appeal endpoint.
Add /log endpoint.
Add rate limiting.
Test with AI-like, human-like, and uncertain examples.
Document final results in README.md.

## AI Tool Plan

This project will use AI assistance in a controlled way. The planning document will be used as the source of truth, and AI-generated code will be checked against the project requirements before being accepted.

---

### M3: Submission Endpoint + First Signal

For Milestone 3, I will provide the AI tool with these planning sections:

* Architecture diagram
* Submission flow
* API surface for `POST /submit`
* Detection Signals section, especially the Groq LLM classification signal

I will ask the AI tool to generate:

* A basic Flask app skeleton
* A `POST /submit` endpoint
* Request validation for `creator_id` and `content`
* A first detection signal function using Groq
* A temporary response format showing the Groq classification, confidence, and reason

I will verify the output by:

* Running the Flask server locally
* Testing the Groq signal function directly before fully wiring it into the endpoint
* Sending a few sample inputs, including AI-like text, human-like text, and very short text
* Checking that the endpoint returns valid JSON
* Checking that missing fields return a clear error response

---

### M4: Second Signal + Confidence Scoring

For Milestone 4, I will provide the AI tool with these planning sections:

* Detection Signals
* Uncertainty Representation
* Signal Combination
* Classification Thresholds
* Architecture diagram

I will ask the AI tool to generate:

* Stylometric heuristic functions
* Vocabulary diversity scoring
* Sentence length uniformity scoring
* Repetition scoring
* Weighted confidence scoring logic
* Final classification logic for `likely_ai`, `likely_human`, and `uncertain`

I will verify the output by:

* Testing the stylometric functions separately with sample text
* Checking that each score is between `0` and `1`
* Comparing scores for clearly AI-like text, clearly human-like text, and short ambiguous text
* Confirming that scores vary meaningfully instead of returning the same value for every input
* Confirming that mixed evidence produces `uncertain`
* Confirming that conservative thresholds prevent weak evidence from becoming `likely_ai`

---

### M5: Production Layer

For Milestone 5, I will provide the AI tool with these planning sections:

* Transparency Label Design
* Appeals Workflow
* Audit Log Plan
* Rate Limiting Plan
* Architecture diagram
* API surface for `POST /appeal` and `GET /log`

I will ask the AI tool to generate:

* Transparency label generation logic
* Audit logging helper functions
* The `POST /appeal` endpoint
* Status update logic that changes appealed content to `under_review`
* The `GET /log` endpoint
* Flask-Limiter rate limiting for `/submit` and `/appeal`

I will verify the output by:

* Testing that all three label variants are reachable:

  * high-confidence AI
  * high-confidence human
  * uncertain
* Submitting content and confirming the classification is written to the audit log
* Submitting an appeal and confirming the appeal is logged
* Confirming that the appealed content status changes to `under_review`
* Calling `GET /log` and checking that classification and appeal entries are visible
* Testing rate limits by sending repeated requests
* Checking that the final API response includes content ID, result, confidence score, label text, signal scores, and status
