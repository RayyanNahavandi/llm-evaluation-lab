import json

import pytest

from llm_eval.dataset import load_dataset


def test_load_dataset_reads_jsonl_and_context(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "case-1",
                "question": "What is RAG?",
                "relevant_chunk_ids": ["source-1"],
                "retrieved_chunk_ids": ["source-1"],
                "context": ["RAG combines retrieval and generation."],
            }
        ),
        encoding="utf-8",
    )

    cases = load_dataset(path)
    assert len(cases) == 1
    assert cases[0].context == ["RAG combines retrieval and generation."]


def test_load_dataset_rejects_duplicate_case_ids(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    row = {
        "id": "same",
        "question": "Question",
        "relevant_chunk_ids": ["a"],
        "retrieved_chunk_ids": ["a"],
    }
    path.write_text(json.dumps(row) + "\n" + json.dumps(row), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate case id"):
        load_dataset(path)
