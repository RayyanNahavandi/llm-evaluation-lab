import json

from anthropic import Anthropic


def judge_answer(
    *,
    api_key: str,
    model: str,
    question: str,
    context: list[str],
    answer: str,
    reference_answer: str,
) -> dict[str, object]:
    """Return model-judge scores as review signals, not ground truth."""
    if not context:
        raise ValueError("Judge scoring requires retrieved context passages.")

    client = Anthropic(api_key=api_key)
    payload = {
        "question": question,
        "reference_answer": reference_answer,
        "retrieved_context": context,
        "candidate_answer": answer,
    }
    response = client.messages.create(
        model=model,
        max_tokens=500,
        system=(
            "You are an evaluation assistant. Judge only the evidence in the retrieved context. "
            "Return valid JSON with numeric faithfulness and relevance values from 0 to 1, "
            "plus a short rationale. Faithfulness measures whether answer claims are supported "
            "by the context. Relevance measures whether the answer addresses the question."
        ),
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
    )
    raw_text = "\n".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    start, end = raw_text.find("{"), raw_text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The judge did not return a JSON object.")

    result = json.loads(raw_text[start : end + 1])
    for metric in ("faithfulness", "relevance"):
        value = float(result[metric])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Judge score {metric} must be between 0 and 1.")
        result[metric] = value
    return result
