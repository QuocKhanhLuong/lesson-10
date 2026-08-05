from __future__ import annotations

from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Any

from airflow.decorators import dag, task

from core.config import load_settings
from pipelines.tasks import (
    build_corrupted_index,
    build_repaired_index,
    check_corrupted_quality,
    check_repaired_quality,
    corrupt_dataset,
    evaluate_corrupted,
    evaluate_repaired,
    generate_comparison_report,
    repair_dataset_from_raw,
)

logger = logging.getLogger("airflow.task")

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
}


@dag(
    dag_id="day10_corruption_repair_pipeline",
    default_args=default_args,
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["day10", "corruption", "repair", "observability"],
)
def day10_corruption_repair_pipeline_dag():
    @task
    def verify_baseline_artifacts() -> dict[str, Any]:
        """Verify baseline artifacts exist before running corruption flow."""
        settings = load_settings()
        required = {
            "clean_json": settings.paths.clean_json,
            "raw_records_json": settings.paths.raw_records_json,
            "eval_testset": settings.paths.eval_testset,
            "baseline_metrics": settings.paths.baseline_metrics,
        }
        missing = [name for name, path in required.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing baseline artifacts: {', '.join(missing)}. Please run day10_baseline_pipeline DAG first."
            )
        return {
            "status": "baseline_verified",
            "clean_json_path": str(settings.paths.clean_json),
            "eval_testset_path": str(settings.paths.eval_testset),
        }

    @task
    def task_corrupt_dataset(verify_info: dict[str, Any]) -> dict[str, Any]:
        """Corrupt baseline clean dataset."""
        return corrupt_dataset()

    @task(retries=2, retry_delay=timedelta(seconds=30))
    def task_build_corrupted_index(corrupt_info: dict[str, Any]) -> dict[str, Any]:
        """Build ChromaDB vector index for corrupted dataset."""
        return build_corrupted_index()

    @task
    def task_evaluate_corrupted(corrupted_index_info: dict[str, Any]) -> dict[str, Any]:
        """Evaluate corrupted vector index against baseline test set."""
        return evaluate_corrupted()

    @task
    def task_check_corrupted_quality(corrupt_info: dict[str, Any]) -> dict[str, Any]:
        """Run quality checks and freshness report for corrupted data."""
        return check_corrupted_quality()

    @task
    def task_repair_dataset_from_raw(verify_info: dict[str, Any]) -> dict[str, Any]:
        """Repair dataset from raw snapshot artifact."""
        return repair_dataset_from_raw()

    @task(retries=2, retry_delay=timedelta(seconds=30))
    def task_build_repaired_index(repair_info: dict[str, Any]) -> dict[str, Any]:
        """Build ChromaDB vector index for repaired dataset."""
        return build_repaired_index()

    @task
    def task_evaluate_repaired(repaired_index_info: dict[str, Any]) -> dict[str, Any]:
        """Evaluate repaired vector index against baseline test set."""
        return evaluate_repaired()

    @task
    def task_check_repaired_quality(repair_info: dict[str, Any]) -> dict[str, Any]:
        """Run quality checks and freshness report for repaired data."""
        return check_repaired_quality()

    @task
    def task_generate_comparison_report(
        corrupted_eval_info: dict[str, Any],
        corrupted_quality_info: dict[str, Any],
        repaired_eval_info: dict[str, Any],
        repaired_quality_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate final comparison markdown report."""
        return generate_comparison_report()

    @task
    def summarize_corruption_run(
        corrupted_eval_info: dict[str, Any],
        corrupted_quality_info: dict[str, Any],
        repaired_eval_info: dict[str, Any],
        repaired_quality_info: dict[str, Any],
        comparison_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and log comparison metrics summary for corruption and repair run."""
        settings = load_settings()
        if not settings.paths.baseline_metrics.exists():
            raise FileNotFoundError(f"Baseline metrics missing at: {settings.paths.baseline_metrics}")

        from core.utils import read_json

        baseline_metrics = read_json(settings.paths.baseline_metrics)

        corrupted_metrics = corrupted_eval_info.get("metrics_summary") or {}
        repaired_metrics = repaired_eval_info.get("metrics_summary") or {}

        corrupted_status = corrupted_quality_info.get("quality_summary", {}).get("status")
        repaired_status = repaired_quality_info.get("quality_summary", {}).get("status")
        report_path = comparison_info.get("report_path")

        if not report_path or not Path(report_path).exists():
            raise FileNotFoundError(f"Comparison report missing at: {report_path}")

        logger.info("=== Corruption Flow Execution Summary ===")
        for metric in (
            "retrieval_hit_rate",
            "mean_token_f1",
            "judge_accuracy",
            "mean_judge_score",
        ):
            b_val = float(baseline_metrics.get(metric, 0.0))
            c_val = float(corrupted_metrics.get(metric, 0.0))
            r_val = float(repaired_metrics.get(metric, 0.0))
            logger.info("%s: baseline=%.4f, corrupted=%.4f, repaired=%.4f", metric, b_val, c_val, r_val)
            print(f"{metric}: baseline={b_val:.4f}, corrupted={c_val:.4f}, repaired={r_val:.4f}")

        logger.info("Corrupted quality: %s", corrupted_status)
        logger.info("Repaired quality: %s", repaired_status)
        logger.info("Comparison report path: %s", report_path)
        logger.info("==========================================")

        print(f"Corrupted quality: {corrupted_status}")
        print(f"Repaired quality: {repaired_status}")
        print(f"Report: {report_path}")

        return {
            "corrupted_quality_status": corrupted_status,
            "repaired_quality_status": repaired_status,
            "report_path": report_path,
        }

    verify_info = verify_baseline_artifacts()

    corrupt_info = task_corrupt_dataset(verify_info)
    corrupted_index_info = task_build_corrupted_index(corrupt_info)
    corrupted_eval_info = task_evaluate_corrupted(corrupted_index_info)
    corrupted_quality_info = task_check_corrupted_quality(corrupt_info)

    repair_info = task_repair_dataset_from_raw(verify_info)
    repaired_index_info = task_build_repaired_index(repair_info)
    repaired_eval_info = task_evaluate_repaired(repaired_index_info)
    repaired_quality_info = task_check_repaired_quality(repair_info)

    comparison_info = task_generate_comparison_report(
        corrupted_eval_info=corrupted_eval_info,
        corrupted_quality_info=corrupted_quality_info,
        repaired_eval_info=repaired_eval_info,
        repaired_quality_info=repaired_quality_info,
    )

    summarize_corruption_run(
        corrupted_eval_info=corrupted_eval_info,
        corrupted_quality_info=corrupted_quality_info,
        repaired_eval_info=repaired_eval_info,
        repaired_quality_info=repaired_quality_info,
        comparison_info=comparison_info,
    )


dag_obj = day10_corruption_repair_pipeline_dag()
