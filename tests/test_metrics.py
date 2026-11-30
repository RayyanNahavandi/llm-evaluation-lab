import pytest

from llm_eval.metrics import (
    citation_recall,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)


def test_retrieval_metrics_reward_relevant_results_near_the_top():
    relevant = ["a", "b"]
    retrieved = ["b", "noise", "a"]

    assert precision_at_k(relevant, retrieved, 3) == pytest.approx(2 / 3)
    assert recall_at_k(relevant, retrieved, 3) == 1.0
    assert reciprocal_rank(relevant, retrieved) == 1.0
    assert 0.0 < ndcg_at_k(relevant, retrieved, 3) <= 1.0


def test_recall_is_zero_when_no_relevant_item_is_retrieved():
    assert recall_at_k(["a"], ["b", "c"], 2) == 0.0


def test_token_f1_is_case_and_punctuation_insensitive():
    assert token_f1("Access control works!", "access control works.") == 1.0


def test_citation_recall_uses_relevant_source_ids():
    assert citation_recall(["a", "b"], ["a", "c"]) == 0.5


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        precision_at_k(["a"], ["a"], 0)
