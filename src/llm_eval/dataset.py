import json
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError


class EvaluationCase(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    relevant_chunk_ids: list[str] = Field(min_length=1)
    retrieved_chunk_ids: list[str]
    reference_answer: str = ""
    generated_answer: str = ""
    cited_chunk_ids: list[str] = Field(default_factory=list)
    context: list[str] = Field(default_factory=list)


def load_dataset(path: str | Path) -> list[EvaluationCase]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            case = EvaluationCase.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(f"Invalid dataset record on line {line_number}: {exc}") from exc
        if case.id in seen_ids:
            raise ValueError(f"Duplicate case id on line {line_number}: {case.id}")
        seen_ids.add(case.id)
        cases.append(case)

    if not cases:
        raise ValueError(f"Dataset contains no records: {dataset_path}")
    return cases
