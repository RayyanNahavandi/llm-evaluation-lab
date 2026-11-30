import math
import re
from collections import Counter
from collections.abc import Iterable


def precision_at_k(relevant_ids: Iterable[str], retrieved_ids: list[str], k: int) -> float:
    _validate_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    top = retrieved_ids[:k]
    return sum(item_id in relevant for item_id in top) / k


def recall_at_k(relevant_ids: Iterable[str], retrieved_ids: list[str], k: int) -> float:
    _validate_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    found = set(retrieved_ids[:k]) & relevant
    return len(found) / len(relevant)


def reciprocal_rank(relevant_ids: Iterable[str], retrieved_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant_ids: Iterable[str], retrieved_ids: list[str], k: int) -> float:
    _validate_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item_id in enumerate(retrieved_ids[:k], start=1)
        if item_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = _tokens(prediction)
    reference_tokens = _tokens(reference)
    if not predicted_tokens or not reference_tokens:
        return 0.0

    overlap = sum((Counter(predicted_tokens) & Counter(reference_tokens)).values())
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def citation_recall(relevant_ids: Iterable[str], cited_ids: Iterable[str]) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(relevant & set(cited_ids)) / len(relevant)


def score_case(case, k: int = 5) -> dict[str, float | str | None]:
    scores: dict[str, float | str | None] = {
        "case_id": case.id,
        f"precision_at_{k}": precision_at_k(case.relevant_chunk_ids, case.retrieved_chunk_ids, k),
        f"recall_at_{k}": recall_at_k(case.relevant_chunk_ids, case.retrieved_chunk_ids, k),
        "mrr": reciprocal_rank(case.relevant_chunk_ids, case.retrieved_chunk_ids),
        f"ndcg_at_{k}": ndcg_at_k(case.relevant_chunk_ids, case.retrieved_chunk_ids, k),
    }

    scores["answer_token_f1"] = (
        token_f1(case.generated_answer, case.reference_answer)
        if case.reference_answer and case.generated_answer
        else None
    )
    # An answer with no citations should score zero, not disappear from the average.
    scores["citation_recall"] = (
        citation_recall(case.relevant_chunk_ids, case.cited_chunk_ids)
        if case.generated_answer
        else None
    )
    return scores


def aggregate_scores(case_scores: list[dict[str, float | str | None]]) -> dict[str, float]:
    metric_names = {key for row in case_scores for key in row if key != "case_id"}
    aggregate: dict[str, float] = {}
    for name in sorted(metric_names):
        values = [
            float(row[name])
            for row in case_scores
            if isinstance(row.get(name), (int, float))
        ]
        if values:
            aggregate[name] = sum(values) / len(values)
    return aggregate


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _validate_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1")
