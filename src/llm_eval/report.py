import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def write_report(
    output_path: str | Path,
    *,
    dataset_path: str | Path,
    k: int,
    case_scores: list[dict[str, Any]],
    aggregate: dict[str, float],
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "k": k,
        "case_count": len(case_scores),
        "aggregate": aggregate,
        "cases": case_scores,
    }
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return path
