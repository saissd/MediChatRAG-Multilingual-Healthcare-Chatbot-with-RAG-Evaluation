"""Audit logging.

Records every query/response cycle to a JSONL file. We deliberately log
the *redacted* query, not the raw one, and we log redaction counts so a
compliance reviewer can see what categories appeared without seeing the
underlying PHI.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from app.core.config import settings


def log_event(event_type: str, payload: dict[str, Any]) -> None:
    if not settings.enable_audit_log:
        return
    settings.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": time.time(),
        "event": event_type,
        **payload,
    }
    with settings.audit_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
