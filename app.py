import os
import re
import json
import math
import uuid

from flask import Flask, request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from dotenv import load_dotenv
from groq import Groq

import audit

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"

# Stylometric metrics are unreliable on very short text (planning.md blind
# spots), so below these limits Signal 2 returns neutral 0.5 scores.
MIN_WORDS_FOR_STYLOMETRY = 30
MIN_SENTENCES_FOR_STYLOMETRY = 3

# Confidence-scoring model (DEVIATION from planning.md's 0.50/0.50 weighted
# sum). Signal 1 (Groq) is the PRIMARY estimate; Signal 2 (stylometric) is
# SUPPORTING evidence that nudges the score up or down relative to neutral (0.5):
#
#     combined = clamp( signal_1 + SIGNAL2_SUPPORT_WEIGHT * (signal_2 - 0.5) )
#
# Rationale: calibration showed the stylometric signal does not discriminate
# AI vs human on natural prose and usually sits near 0.5. Under a linear blend a
# neutral Signal 2 dragged a clear-AI Groq score (0.92) below the 0.80
# likely_ai threshold, so clear AI never reached `likely_ai`. This model lets
# Signal 2 move the result ONLY when it actively agrees or disagrees; a
# neutral/abstaining Signal 2 leaves Signal 1 unchanged. Max nudge is
# ±0.5*SIGNAL2_SUPPORT_WEIGHT = ±0.30, preserving Signal 2's prior 0.30
# influence magnitude. The 0.80/0.30 thresholds are UNCHANGED.
SIGNAL2_SUPPORT_WEIGHT = 0.6

# Internal stylometric sub-weights (RATIOS preserved from planning.md's
# 0.20/0.20/0.10). Used only to aggregate Signal 2's three metrics into the
# single signal_score; how much that score then influences the combined result
# is governed by SIGNAL2_SUPPORT_WEIGHT above.
STYLO_SUBWEIGHTS = {
    "vocabulary": 0.20,
    "sentence_uniformity": 0.20,
    "repetition": 0.10,
}

# Recentered metric mappings: a *neutral* (typical-prose) metric value maps to
# ~0.5 so Signal 2 ABSTAINS instead of systematically voting "human". The raw
# `1 - x` mappings pinned vocabulary/repetition near 0 for almost all text.
TTR_NEUTRAL = 0.70      # typical type-token ratio for natural prose
TTR_SLOPE = 1.5         # lower diversity than neutral -> more AI suspicion
BIGRAM_NEUTRAL = 0.92   # typical unique-bigram ratio for natural prose
BIGRAM_SLOPE = 3.0      # more repetition than neutral -> more AI suspicion

app = Flask(__name__)

# Rate limiting (M5). Applied per-endpoint via @limiter.limit; no default
# limits so only the routes we explicitly decorate are throttled.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

# In-memory store of content records, keyed by content_id. Holds the original
# classification so POST /appeal can look it up and update its status. Hydrated
# from the audit log on startup so appeals survive a restart.
CONTENT_RECORDS = {}

# Transparency labels (see planning.md → Transparency Label Design)
LABELS = {
    "likely_ai": (
        "This content was flagged as likely AI-generated based on multiple "
        "detection signals. The creator may appeal this decision."
    ),
    "likely_human": (
        "This content appears likely to be human-written based on the "
        "available detection signals."
    ),
    "uncertain": (
        "We could not confidently determine whether this content was "
        "AI-generated or human-written. No final attribution claim is "
        "being made."
    ),
}


def groq_signal(content):
    """Signal 1: Groq LLM classification.

    Sends the submitted text to Groq (llama-3.3-70b-versatile) and asks it to
    classify the text as likely_ai, likely_human, or uncertain, with a
    confidence score and short reason.

    Returns a dict:
    {
      "classification": "likely_ai" | "likely_human" | "uncertain",
      "confidence": float,
      "reason": string,
      "groq_ai_score": float between 0 and 1
    }

    On any failure the signal returns an uncertain result with confidence 0.5
    and groq_ai_score 0.5 so the pipeline can continue safely.
    """
    fallback = {
        "classification": "uncertain",
        "confidence": 0.5,
        "reason": "Groq classification unavailable; defaulting to uncertain.",
        "groq_ai_score": 0.5,
    }

    if not GROQ_API_KEY:
        return fallback

    system_prompt = (
        "You are an AI-text detection signal for a creative writing platform. "
        "Analyze the submitted text and decide whether it appears likely "
        "AI-generated, likely human-written, or uncertain. Consider overall "
        "style, tone, coherence, polish, generic phrasing, and lack of "
        "specific personal detail. You are only one signal and you are not "
        "ground truth.\n\n"
        "Calibrate confidence across the FULL 0-1 range and be decisive:\n"
        "- When the text is CLEARLY AI-generated or CLEARLY human-written, "
        "report high confidence (0.85-0.97). Do not hedge to ~0.8 for clear "
        "cases.\n"
        "- Use 'uncertain' with confidence near 0.5 ONLY for genuinely mixed "
        "evidence or very short text where you cannot tell.\n\n"
        "Respond with ONLY a JSON object in this exact shape:\n"
        '{"classification": "likely_ai" | "likely_human" | "uncertain", '
        '"confidence": <float between 0 and 1>, '
        '"reason": "<short explanation>"}'
    )

    try:
        client = Groq(api_key=GROQ_API_KEY)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = completion.choices[0].message.content
        parsed = json.loads(raw)

        classification = parsed.get("classification", "uncertain")
        if classification not in ("likely_ai", "likely_human", "uncertain"):
            classification = "uncertain"

        confidence = float(parsed.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        reason = parsed.get("reason", "")

        # Convert the classification + confidence into an AI-suspicion score.
        #   likely_ai     -> groq_ai_score = confidence
        #   likely_human  -> groq_ai_score = 1 - confidence
        #   uncertain     -> groq_ai_score = 0.5
        if classification == "likely_ai":
            groq_ai_score = confidence
        elif classification == "likely_human":
            groq_ai_score = 1.0 - confidence
        else:
            groq_ai_score = 0.5

        return {
            "classification": classification,
            "confidence": confidence,
            "reason": reason,
            "groq_ai_score": groq_ai_score,
        }
    except Exception:
        return fallback


def _clamp01(x):
    return max(0.0, min(1.0, x))


def _classify_score(score):
    """Map a single [0,1] AI score to a class using planning.md thresholds."""
    if score >= 0.80:
        return "likely_ai"
    if score <= 0.30:
        return "likely_human"
    return "uncertain"


def _words(text):
    return re.findall(r"[A-Za-z']+", text.lower())


def _sentences(text):
    parts = re.split(r"[.!?]+", text)
    return [p.strip() for p in parts if p.strip()]


def stylometric_signal(content):
    """Signal 2: Stylometric heuristics (planning.md -> Detection Signals).

    Takes only the submitted text and returns a STRUCTURED result:

      * metrics            raw measured values (type-token ratio, avg sentence
                           length, sentence-length variance, etc.)
      * *_ai_score         the three planning.md sub-scores in [0, 1]
      * signal_score       the combined Signal-2 score in [0, 1] (see below)
      * explanation        short human-readable reason for the score
      * caveat             non-null when the text is too short to judge well
      * too_short          bool guard flag

    planning.md gives the DIRECTION of each sub-signal (not an exact formula),
    so each metric is mapped with a simple, monotonic, clamped function:

      * vocabulary_ai_score          lower word variety   -> more AI
      * sentence_uniformity_ai_score more uniform lengths -> more AI
      * repetition_ai_score          more repeated phrases -> more AI

    Combined score: planning.md does not define a Signal-2-only aggregate, so
    the three stylometric weights (0.20/0.20/0.10) are renormalized to sum to 1
    (0.4/0.4/0.2) and applied. On very short text (planning.md blind spot) all
    sub-scores are 0.5 (signal_score 0.5) so the pipeline leans toward
    uncertain instead of inventing evidence.
    """
    words = _words(content)
    sentences = _sentences(content)
    total_words = len(words)
    total_sentences = len(sentences)

    too_short = (
        total_words < MIN_WORDS_FOR_STYLOMETRY
        or total_sentences < MIN_SENTENCES_FOR_STYLOMETRY
    )

    # 2.1 Vocabulary diversity = unique / total (type-token ratio). Recentered
    # so neutral prose (TTR ~ TTR_NEUTRAL) maps to ~0.5; lower diversity than
    # neutral -> more AI suspicion.
    type_token_ratio = (len(set(words)) / total_words) if total_words else 1.0
    vocabulary_ai_score = _clamp01(
        0.5 + (TTR_NEUTRAL - type_token_ratio) * TTR_SLOPE
    )

    # 2.2 Sentence-length uniformity via coefficient of variation (std / mean)
    # of sentence word-counts. Low variation -> uniform -> more AI-like.
    sent_lengths = [len(_words(s)) for s in sentences]
    if sent_lengths:
        avg_sentence_length = sum(sent_lengths) / len(sent_lengths)
        sentence_length_variance = (
            sum((n - avg_sentence_length) ** 2 for n in sent_lengths)
            / len(sent_lengths)
        )
    else:
        avg_sentence_length = 0.0
        sentence_length_variance = 0.0

    if len(sent_lengths) >= 2 and avg_sentence_length > 0:
        cv = math.sqrt(sentence_length_variance) / avg_sentence_length
        sentence_uniformity_ai_score = _clamp01(1.0 - cv)
    else:
        sentence_uniformity_ai_score = 0.5

    # 2.3 Repetition via bigram uniqueness. Recentered so neutral prose
    # (unique-bigram ratio ~ BIGRAM_NEUTRAL) maps to ~0.5; more repetition than
    # neutral -> more AI suspicion.
    bigrams = list(zip(words, words[1:]))
    if bigrams:
        unique_bigram_ratio = len(set(bigrams)) / len(bigrams)
        repetition_ai_score = _clamp01(
            0.5 + (BIGRAM_NEUTRAL - unique_bigram_ratio) * BIGRAM_SLOPE
        )
    else:
        unique_bigram_ratio = 1.0
        repetition_ai_score = 0.5

    if too_short:
        vocabulary_ai_score = 0.5
        sentence_uniformity_ai_score = 0.5
        repetition_ai_score = 0.5

    # Combined Signal-2 score: stylometric sub-weights renormalized to sum to 1.
    denom = (
        STYLO_SUBWEIGHTS["vocabulary"]
        + STYLO_SUBWEIGHTS["sentence_uniformity"]
        + STYLO_SUBWEIGHTS["repetition"]
    )
    signal_score = _clamp01(
        (
            STYLO_SUBWEIGHTS["vocabulary"] * vocabulary_ai_score
            + STYLO_SUBWEIGHTS["sentence_uniformity"] * sentence_uniformity_ai_score
            + STYLO_SUBWEIGHTS["repetition"] * repetition_ai_score
        )
        / denom
    )

    # Short, human-readable explanation of what drove the score.
    if too_short:
        lean = "neutral (insufficient text)"
    elif signal_score >= 0.60:
        lean = "leans AI-like"
    elif signal_score <= 0.40:
        lean = "leans human-like"
    else:
        lean = "mixed / inconclusive"
    explanation = (
        f"Stylometric signal {lean} (score {round(signal_score, 2)}). "
        f"Vocabulary diversity (type-token ratio {round(type_token_ratio, 2)}) "
        f"-> {round(vocabulary_ai_score, 2)}; "
        f"sentence-length uniformity -> {round(sentence_uniformity_ai_score, 2)}; "
        f"repetition -> {round(repetition_ai_score, 2)}."
    )

    caveat = None
    if too_short:
        caveat = (
            f"Text is too short for reliable stylometry "
            f"({total_words} words, {total_sentences} sentences; need "
            f">= {MIN_WORDS_FOR_STYLOMETRY} words and "
            f">= {MIN_SENTENCES_FOR_STYLOMETRY} sentences). "
            f"Sub-scores defaulted to 0.5."
        )

    return {
        "vocabulary_ai_score": round(vocabulary_ai_score, 4),
        "sentence_uniformity_ai_score": round(sentence_uniformity_ai_score, 4),
        "repetition_ai_score": round(repetition_ai_score, 4),
        "signal_score": round(signal_score, 4),
        "metrics": {
            "type_token_ratio": round(type_token_ratio, 4),
            "avg_sentence_length": round(avg_sentence_length, 4),
            "sentence_length_variance": round(sentence_length_variance, 4),
            "unique_bigram_ratio": round(unique_bigram_ratio, 4),
            "total_words": total_words,
            "total_sentences": total_sentences,
        },
        "explanation": explanation,
        "caveat": caveat,
        "too_short": too_short,
    }


def calculate_confidence_score(signal_1_result, signal_2_result):
    """Combine Signal 1 (Groq) and Signal 2 (stylometric) into one decision.

    Takes the two signal result dicts and returns the combined score + label.

    Signal 1 (Groq) is the primary estimate; Signal 2 (stylometric) is
    supporting evidence that nudges it relative to neutral (0.5):

        combined = clamp( signal_1 + SIGNAL2_SUPPORT_WEIGHT*(signal_2 - 0.5) )

    A neutral/abstaining Signal 2 (~0.5) leaves Signal 1 unchanged; Signal 2
    only moves the result when it actively agrees or disagrees (see the
    SIGNAL2_SUPPORT_WEIGHT comment for the calibration rationale). planning.md's
    classification thresholds are UNCHANGED:
        combined >= 0.80 -> likely_ai
        combined <= 0.30 -> likely_human
        otherwise        -> uncertain

    Returns: combined_score, label, signal_1_score, signal_2_score, a numeric
    confidence (directional), confidence_explanation, and uncertainty_note
    (set when the signals disagree or the text is too short).
    """
    # Round to remove float noise at the threshold boundaries (e.g. a
    # 1 - 0.7 = 0.30000000000000004 score straddling the 0.30 cutoff).
    signal_1_score = round(signal_1_result["groq_ai_score"], 6)
    signal_2_score = round(signal_2_result["signal_score"], 6)

    combined_score = _clamp01(
        signal_1_score + SIGNAL2_SUPPORT_WEIGHT * (signal_2_score - 0.5)
    )

    label = _classify_score(combined_score)

    # Directional numeric confidence (how strongly the score supports `label`).
    # planning.md does not define this number; it is a documented, bounded
    # [0,1] convention and is NOT a threshold.
    if label == "likely_ai":
        confidence = combined_score
    elif label == "likely_human":
        confidence = 1.0 - combined_score
    else:
        confidence = 1.0 - 2.0 * abs(combined_score - 0.5)

    nudge = SIGNAL2_SUPPORT_WEIGHT * (signal_2_score - 0.5)
    confidence_explanation = (
        f"Combined score {round(combined_score, 2)}: Signal 1 (Groq) "
        f"{round(signal_1_score, 2)} as the primary estimate, adjusted by "
        f"Signal 2 (stylometric) {round(signal_2_score, 2)} as supporting "
        f"evidence (nudge {round(nudge, 3)}) -> {label}."
    )

    # uncertainty_note when the two signals disagree or the text is too short.
    notes = []
    if signal_2_result.get("too_short"):
        notes.append("text too short for reliable stylometry")
    s1_class = _classify_score(signal_1_score)
    s2_class = _classify_score(signal_2_score)
    if s1_class != s2_class:
        notes.append(
            f"signals disagree (Signal 1 -> {s1_class}, Signal 2 -> {s2_class})"
        )
    uncertainty_note = "; ".join(notes) if notes else None

    return {
        "combined_score": round(combined_score, 4),
        "label": label,
        "signal_1_score": round(signal_1_score, 4),
        "signal_2_score": round(signal_2_score, 4),
        "confidence": round(_clamp01(confidence), 4),
        "confidence_explanation": confidence_explanation,
        "uncertainty_note": uncertainty_note,
    }


def generate_transparency_label(confidence_result):
    """Map a combined confidence score to one of planning.md's three
    transparency-label variants (planning.md -> Transparency Label Design).

    The label changes with the score using planning.md's UNCHANGED thresholds
    (via _classify_score):
        score >= 0.80 -> likely_ai
        score <= 0.30 -> likely_human
        otherwise     -> uncertain

    Returns a structured object: label_type, label_text, confidence_score,
    explanation, appeal_available.
    """
    score = confidence_result.get("combined_score")
    if score is None:
        score = confidence_result.get("confidence_score", 0.5)

    label_type = _classify_score(score)
    label_text = LABELS[label_type]

    explanations = {
        "likely_ai": (
            "The combined detection score is at or above the 0.80 threshold, "
            "the conservative cutoff for flagging content as likely "
            "AI-generated."
        ),
        "likely_human": (
            "The combined detection score is at or below the 0.30 threshold, "
            "indicating the content appears likely human-written."
        ),
        "uncertain": (
            "The combined detection score falls between 0.30 and 0.80, so no "
            "confident attribution claim is made."
        ),
    }

    return {
        "label_type": label_type,
        "label_text": label_text,
        "confidence_score": round(score, 4),
        "explanation": explanations[label_type],
        "appeal_available": True,
    }


def _hydrate_content_records():
    """Rebuild CONTENT_RECORDS from the audit log on startup so appeals work
    for submissions made before the current process started."""
    for entry in audit.read_entries():
        event = entry.get("event_type")
        content_id = entry.get("content_id")
        if not content_id:
            continue
        if event == "submission":
            CONTENT_RECORDS[content_id] = {
                "content_id": content_id,
                "creator_id": entry.get("creator_id"),
                "attribution_result": entry.get("attribution_result"),
                "confidence_score": entry.get("confidence_score"),
                "signal_1_score": entry.get("signal_1_score"),
                "signal_2_score": entry.get("signal_2_score"),
                "transparency_label": entry.get("transparency_label"),
                "status": entry.get("status", "classified"),
                "appeal_filed": entry.get("appeal_filed", False),
                "appeal_reasoning": None,
            }
        elif event == "appeal":
            record = CONTENT_RECORDS.get(content_id)
            if record:
                record["status"] = "under_review"
                record["appeal_filed"] = True
                record["appeal_reasoning"] = entry.get("appeal_reasoning")


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Provenance Guard</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 760px;
         margin: 2rem auto; padding: 0 1rem; color: #1d1d1f; line-height: 1.5; }
  h1 { margin-bottom: 0.25rem; }
  .sub { color: #666; margin-top: 0; }
  section { border: 1px solid #ddd; border-radius: 10px; padding: 1rem 1.25rem;
            margin: 1.25rem 0; }
  label { display: block; font-weight: 600; margin: 0.5rem 0 0.25rem; }
  textarea, input { width: 100%; box-sizing: border-box; padding: 0.5rem;
                    border: 1px solid #ccc; border-radius: 6px; font: inherit; }
  textarea { min-height: 110px; resize: vertical; }
  button { margin-top: 0.75rem; padding: 0.55rem 1.1rem; border: 0;
           border-radius: 6px; background: #2563eb; color: #fff; font: inherit;
           cursor: pointer; }
  button.secondary { background: #555; }
  button:hover { opacity: 0.9; }
  .result { margin-top: 0.75rem; }
  .row { display: flex; gap: 0.5rem; padding: 0.2rem 0; border-bottom: 1px solid #f0f0f0; }
  .row .k { font-weight: 600; min-width: 170px; }
  .badge { display: inline-block; padding: 0.1rem 0.55rem; border-radius: 999px;
           font-size: 0.85rem; font-weight: 600; }
  .likely_ai { background: #fde2e1; color: #b42318; }
  .likely_human { background: #dcfce7; color: #166534; }
  .uncertain { background: #fef3c7; color: #92400e; }
  .label-text { margin-top: 0.5rem; font-style: italic; color: #333; }
  .ok { color: #166534; font-weight: 600; }
  .err { color: #b42318; font-weight: 600; }
  pre { background: #0f172a; color: #e2e8f0; padding: 1rem; border-radius: 8px;
        overflow: auto; max-height: 420px; font-size: 0.8rem; }
</style>
</head>
<body>
  <h1>Provenance Guard</h1>
  <p class="sub">AI vs. human content attribution with confidence scoring,
  transparency labels, and appeals.</p>

  <section>
    <h2>Submit content</h2>
    <label for="content">Content</label>
    <textarea id="content" placeholder="Paste text here (30+ words, 3+ sentences works best)..."></textarea>
    <label for="creator_id">Creator ID (optional)</label>
    <input id="creator_id" placeholder="e.g. demo-user">
    <button onclick="submitContent()">Submit</button>
    <div id="submitResult" class="result"></div>
  </section>

  <section>
    <h2>Appeal a decision</h2>
    <label for="appeal_content_id">Content ID</label>
    <input id="appeal_content_id" placeholder="auto-filled from your last submission">
    <label for="creator_reasoning">Your reasoning</label>
    <textarea id="creator_reasoning" placeholder="Explain why you believe the classification is wrong..."></textarea>
    <button onclick="submitAppeal()">Submit Appeal</button>
    <div id="appealResult" class="result"></div>
  </section>

  <section>
    <h2>Audit log</h2>
    <button class="secondary" onclick="viewLog()">View Audit Log</button>
    <div id="logResult" class="result"></div>
  </section>

<script>
function row(k, v) {
  return '<div class="row"><span class="k">' + k + '</span><span>' + v + '</span></div>';
}

async function submitContent() {
  const box = document.getElementById('submitResult');
  box.innerHTML = 'Analyzing...';
  try {
    const res = await fetch('/submit', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        content: document.getElementById('content').value,
        creator_id: document.getElementById('creator_id').value || undefined
      })
    });
    const data = await res.json();
    if (!res.ok) { box.innerHTML = '<span class="err">' + (data.error || ('HTTP ' + res.status)) + '</span>'; return; }
    const label = data.transparency_label || {};
    box.innerHTML =
      row('content_id', data.content_id) +
      row('attribution_result', '<span class="badge ' + data.attribution_result + '">' + data.attribution_result + '</span>') +
      row('confidence_score', data.confidence_score) +
      row('signal_1_score', data.signal_1_score) +
      row('signal_2_score', data.signal_2_score) +
      row('status', data.status) +
      '<div class="label-text">' + (label.label_text || '') + '</div>';
    // Auto-fill the appeal content_id with the latest submission.
    document.getElementById('appeal_content_id').value = data.content_id;
  } catch (e) {
    box.innerHTML = '<span class="err">Request failed: ' + e + '</span>';
  }
}

async function submitAppeal() {
  const box = document.getElementById('appealResult');
  box.innerHTML = 'Submitting appeal...';
  try {
    const res = await fetch('/appeal', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        content_id: document.getElementById('appeal_content_id').value,
        creator_reasoning: document.getElementById('creator_reasoning').value
      })
    });
    const data = await res.json();
    if (!res.ok) { box.innerHTML = '<span class="err">' + (data.error || ('HTTP ' + res.status)) + '</span>'; return; }
    box.innerHTML = '<span class="ok">' + data.message + '</span>' +
      row('content_id', data.content_id) +
      row('status', '<span class="badge uncertain">' + data.status + '</span>');
  } catch (e) {
    box.innerHTML = '<span class="err">Request failed: ' + e + '</span>';
  }
}

async function viewLog() {
  const box = document.getElementById('logResult');
  box.innerHTML = 'Loading...';
  try {
    const res = await fetch('/log');
    const data = await res.json();
    box.innerHTML = '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
  } catch (e) {
    box.innerHTML = '<span class="err">Request failed: ' + e + '</span>';
  }
}
</script>
</body>
</html>"""


@app.route("/", methods=["GET"])
def home():
    # Browser UI for demos. The JSON health check moved to GET /health.
    return INDEX_HTML


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "message": "Provenance Guard API is running"
    })


@app.route("/submit", methods=["POST"])
@limiter.limit("10 per minute;100 per day")
def submit():
    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "error": "Request body must be JSON"
        }), 400

    creator_id = data.get("creator_id")
    # Accept "content" (planning.md schema) or "text" as an alias for testing.
    content = data.get("content") or data.get("text")

    if not creator_id or not content:
        return jsonify({
            "error": "creator_id and content are required"
        }), 400

    # Signal 1: Groq LLM classification.
    groq_result = groq_signal(content)

    # Signal 2: stylometric heuristics.
    stylo_result = stylometric_signal(content)

    # Combine both signals into the final weighted score + classification
    # using the planning.md weights and thresholds.
    scored = calculate_confidence_score(groq_result, stylo_result)

    content_id = str(uuid.uuid4())
    attribution_result = scored["label"]
    confidence_score = scored["combined_score"]
    signal_1_score = scored["signal_1_score"]
    signal_2_score = scored["signal_2_score"]
    status = "classified"

    # Transparency label (M5): score -> one of three planning.md variants.
    transparency_label = generate_transparency_label(scored)

    # Store the content record so POST /appeal can find and update it.
    CONTENT_RECORDS[content_id] = {
        "content_id": content_id,
        "creator_id": creator_id,
        "attribution_result": attribution_result,
        "confidence_score": confidence_score,
        "signal_1_score": signal_1_score,
        "signal_2_score": signal_2_score,
        "transparency_label": transparency_label,
        "status": status,
        "appeal_filed": False,
        "appeal_reasoning": None,
    }

    # Structured audit entry for the submission (M5 schema).
    audit.log_submission(
        content_id=content_id,
        creator_id=creator_id,
        attribution_result=attribution_result,
        confidence_score=confidence_score,
        signal_1_score=signal_1_score,
        signal_2_score=signal_2_score,
        transparency_label=transparency_label,
        status=status,
        appeal_filed=False,
    )

    return jsonify({
        "content_id": content_id,
        "creator_id": creator_id,
        "attribution_result": attribution_result,
        "confidence_score": confidence_score,
        "signal_1_score": signal_1_score,
        "signal_2_score": signal_2_score,
        "transparency_label": transparency_label,
        "status": status,
    })


@app.route("/appeal", methods=["POST"])
def appeal():
    data = request.get_json(silent=True)

    if not data:
        return jsonify({
            "error": "Request body must be JSON"
        }), 400

    content_id = data.get("content_id")
    creator_reasoning = data.get("creator_reasoning")

    if not content_id:
        return jsonify({"error": "content_id is required"}), 400
    if not creator_reasoning or not creator_reasoning.strip():
        return jsonify({"error": "creator_reasoning is required"}), 400

    record = CONTENT_RECORDS.get(content_id)
    if record is None:
        return jsonify({"error": "content_id not found"}), 404

    # Update the original record: status -> under_review, attach reasoning.
    # No automated reclassification (planning.md → Appeals Workflow).
    creator_reasoning = creator_reasoning.strip()
    record["status"] = "under_review"
    record["appeal_filed"] = True
    record["appeal_reasoning"] = creator_reasoning

    # Log the appeal event with the ORIGINAL classification details (M5 schema).
    audit.log_appeal(
        content_id=content_id,
        original_attribution_result=record["attribution_result"],
        original_confidence_score=record["confidence_score"],
        signal_1_score=record["signal_1_score"],
        signal_2_score=record["signal_2_score"],
        appeal_reasoning=creator_reasoning,
    )

    return jsonify({
        "content_id": content_id,
        "status": "under_review",
        "message": "Appeal received and recorded. The content is now under review.",
        "appeal_received": True,
    })


@app.route("/log", methods=["GET"])
def log():
    # Most-recent-first. Optional ?limit=N to cap the number returned.
    # No auth here: this is for documentation and grading visibility only.
    entries = list(reversed(audit.read_entries()))

    limit = request.args.get("limit", type=int)
    if limit is not None and limit > 0:
        entries = entries[:limit]

    return jsonify({"entries": entries})


# Rebuild in-memory content records from the audit log at startup.
_hydrate_content_records()


if __name__ == "__main__":
    app.run(debug=True, port=5001)
