"""Structured audit log helpers for Provenance Guard.

Every classification (and, in M5, every appeal) is written here as one JSON
object per line (JSON Lines). This keeps the log append-only and easy to read
back as a JSON array for the GET /log endpoint.

Schema follows planning.md → Audit Log Plan.
"""

import os
import json
from datetime import datetime, timezone

LOG_PATH = os.path.join(os.path.dirname(__file__), "audit_log.jsonl")


def _now_iso():
    """Return the current UTC time as ISO 8601 with millisecond precision."""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def write_entry(entry):
    """Append a single structured entry (dict) to the audit log."""
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def log_submission(content_id, creator_id, attribution_result, confidence_score,
                   signal_1_score, signal_2_score, transparency_label,
                   status="classified", appeal_filed=False):
    """Build and persist a submission audit entry (M5 schema).

    Captures the timestamp, content_id, attribution result, confidence score,
    both signal scores, the transparency label, status, and appeal flag.
    """
    entry = {
        "timestamp": _now_iso(),
        "event_type": "submission",
        "content_id": content_id,
        "creator_id": creator_id,
        "attribution_result": attribution_result,
        "confidence_score": confidence_score,
        "signal_1_score": signal_1_score,
        "signal_2_score": signal_2_score,
        "transparency_label": transparency_label,
        "status": status,
        "appeal_filed": appeal_filed,
    }
    return write_entry(entry)


def log_appeal(content_id, original_attribution_result, original_confidence_score,
               signal_1_score, signal_2_score, appeal_reasoning,
               status="under_review"):
    """Build and persist an appeal audit entry (M5 schema).

    Records the original classification details alongside the creator's appeal
    reasoning and the updated under_review status.
    """
    entry = {
        "timestamp": _now_iso(),
        "event_type": "appeal",
        "content_id": content_id,
        "original_attribution_result": original_attribution_result,
        "original_confidence_score": original_confidence_score,
        "signal_1_score": signal_1_score,
        "signal_2_score": signal_2_score,
        "status": status,
        "appeal_filed": True,
        "appeal_reasoning": appeal_reasoning,
    }
    return write_entry(entry)


def read_entries():
    """Read all audit entries back as a list of dicts (used by GET /log in M5)."""
    if not os.path.exists(LOG_PATH):
        return []
    entries = []
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries
