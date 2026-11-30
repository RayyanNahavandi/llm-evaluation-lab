import json
import os
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from llm_eval.config import Settings
from llm_eval.dataset import load_dataset
from llm_eval.metrics import aggregate_scores, score_case
from llm_eval.report import write_report

app = typer.Typer(add_completion=False, help="Run repeatable retrieval and answer evaluations.")


@app.command()
def evaluate(
    dataset: Annotated[
        Path,
        typer.Option(exists=True, readable=True, help="JSONL evaluation dataset."),
    ],
    k: Annotated[int, typer.Option(min=1, help="Cutoff used for ranking metrics.")] = 5,
    output: Annotated[
        Path,
        typer.Option(help="Where to write the JSON report."),
    ] = Path("reports/latest.json"),
    judge: Annotated[
        bool,
        typer.Option(help="Run optional Claude faithfulness and relevance scoring."),
    ] = False,
    mlflow: Annotated[
        bool,
        typer.Option(help="Log aggregate metrics and the report to MLflow."),
    ] = False,
) -> None:
    load_dotenv()
    cases = load_dataset(dataset)
    case_scores = [score_case(case, k=k) for case in cases]
    settings = Settings.from_env()

    if judge:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise typer.BadParameter("Set ANTHROPIC_API_KEY in .env before using --judge.")
        try:
            from llm_eval.judge import judge_answer
        except ImportError as exc:
            raise typer.BadParameter("Install the judge extra with: pip install -e '.[judge]'") from exc

        for case, scores in zip(cases, case_scores, strict=True):
            scores["judge_faithfulness"] = None
            scores["judge_relevance"] = None
            if not case.generated_answer or not case.context:
                typer.echo(f"Skipping judge for {case.id}: answer or context is missing.", err=True)
                continue
            result = judge_answer(
                api_key=api_key,
                model=settings.anthropic_model,
                question=case.question,
                context=case.context,
                answer=case.generated_answer,
                reference_answer=case.reference_answer,
            )
            scores["judge_faithfulness"] = float(result["faithfulness"])
            scores["judge_relevance"] = float(result["relevance"])
            scores["judge_rationale"] = str(result.get("rationale", ""))

    aggregate = aggregate_scores(case_scores)
    report_path = write_report(
        output,
        dataset_path=dataset,
        k=k,
        case_scores=case_scores,
        aggregate=aggregate,
    )

    if mlflow:
        try:
            import mlflow
        except ImportError as exc:
            raise typer.BadParameter("Install the tracking extra with: pip install -e '.[tracking]'") from exc

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("llm-evaluation-lab")
        with mlflow.start_run():
            mlflow.log_params({"dataset": str(dataset), "k": k, "case_count": len(cases)})
            mlflow.log_metrics(aggregate)
            mlflow.log_artifact(str(report_path))

    typer.echo(
        json.dumps(
            {"case_count": len(cases), "aggregate": aggregate, "report": str(report_path)},
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
