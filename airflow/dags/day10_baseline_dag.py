from __future__ import annotations

from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Any

from airflow.decorators import dag, task

from pipelines.tasks import (
    build_baseline_index,
    check_baseline_quality,
    clean_raw_data,
    evaluate_baseline,
    generate_baseline_report,
    ingest_raw_data,
    prepare_evaluation_set,
)

logger = logging.getLogger("airflow.task")

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
}


@dag(
    dag_id="day10_baseline_pipeline",
    default_args=default_args,
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["day10", "baseline", "rag", "observability"],
)
def day10_baseline_pipeline_dag():
    @task(retries=2, retry_delay=timedelta(seconds=30))
    def task_ingest_raw_data() -> dict[str, Any]:
        """Fetch or load raw Crossref records snapshot."""
        return ingest_raw_data()

    @task
    def task_clean_raw_data(ingest_info: dict[str, Any]) -> dict[str, Any]:
        """Clean raw records and save clean CSV and JSON artifacts."""
        return clean_raw_data()

    @task(retries=2, retry_delay=timedelta(seconds=30))
    def task_build_baseline_index(clean_info: dict[str, Any]) -> dict[str, Any]:
        """Build ChromaDB vector collection for baseline clean dataset."""
        return build_baseline_index()

    @task
    def task_prepare_evaluation_set(clean_info: dict[str, Any]) -> dict[str, Any]:
        """Prepare or reuse deterministic evaluation set."""
        return prepare_evaluation_set()

    @task
    def task_evaluate_baseline(
        index_info: dict[str, Any], testset_info: dict[str, Any]
    ) -> dict[str, Any]:
        """Evaluate baseline vector index against evaluation set."""
        return evaluate_baseline()

    @task
    def task_check_baseline_quality(clean_info: dict[str, Any]) -> dict[str, Any]:
        """Run quality checks and freshness report for baseline clean data."""
        return check_baseline_quality()

    @task
    def task_generate_baseline_report(
        eval_info: dict[str, Any], quality_info: dict[str, Any]
    ) -> dict[str, Any]:
        """Generate phase 1 markdown report and demo answers."""
        return generate_baseline_report()

    @task
    def summarize_baseline_run(
        ingest_info: dict[str, Any],
        clean_info: dict[str, Any],
        eval_info: dict[str, Any],
        quality_info: dict[str, Any],
        report_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and log summary metrics for the baseline pipeline run."""
        raw_count = ingest_info.get("record_count")
        clean_count = clean_info.get("row_count")
        metrics_summary = eval_info.get("metrics_summary") or {}
        sample_count = metrics_summary.get("samples")
        retrieval_hit_rate = metrics_summary.get("retrieval_hit_rate")
        mean_token_f1 = metrics_summary.get("mean_token_f1")
        quality_status = quality_info.get("quality_summary", {}).get("status")
        freshness_is_fresh = quality_info.get("freshness_summary", {}).get("is_fresh")
        freshness_status = "fresh" if freshness_is_fresh else "stale"
        report_path = report_info.get("report_path")

        if raw_count is None or clean_count is None or sample_count is None:
            raise ValueError(
                f"Missing required execution counts: raw={raw_count}, clean={clean_count}, samples={sample_count}"
            )

        if retrieval_hit_rate is None or mean_token_f1 is None:
            raise ValueError(
                f"Missing required metric summaries: hit_rate={retrieval_hit_rate}, token_f1={mean_token_f1}"
            )

        if not quality_status or not report_path or not Path(report_path).exists():
            raise FileNotFoundError(f"Missing quality status or report artifact at: {report_path}")

        logger.info("=== Baseline Pipeline Execution Summary ===")
        logger.info("Raw record count: %d", raw_count)
        logger.info("Clean record count: %d", clean_count)
        logger.info("Evaluation sample count: %d", sample_count)
        logger.info("Retrieval hit rate: %.4f", float(retrieval_hit_rate))
        logger.info("Mean token F1: %.4f", float(mean_token_f1))
        logger.info("Quality status: %s", quality_status)
        logger.info("Freshness status: %s", freshness_status)
        logger.info("Baseline report path: %s", report_path)
        logger.info("==========================================")

        print(f"Raw records: {raw_count}")
        print(f"Clean records: {clean_count}")
        print(f"Evaluation samples: {sample_count}")
        print(f"Retrieval hit rate: {float(retrieval_hit_rate):.4f}")
        print(f"Mean token F1: {float(mean_token_f1):.4f}")
        print(f"Quality status: {quality_status}")
        print(f"Freshness status: {freshness_status}")
        print(f"Baseline report path: {report_path}")

        return {
            "raw_record_count": raw_count,
            "clean_record_count": clean_count,
            "evaluation_sample_count": sample_count,
            "retrieval_hit_rate": retrieval_hit_rate,
            "mean_token_f1": mean_token_f1,
            "quality_status": quality_status,
            "freshness_status": freshness_status,
            "report_path": report_path,
        }

    ingest_res = task_ingest_raw_data()
    clean_res = task_clean_raw_data(ingest_res)

    index_res = task_build_baseline_index(clean_res)
    testset_res = task_prepare_evaluation_set(clean_res)

    eval_res = task_evaluate_baseline(index_res, testset_res)
    quality_res = task_check_baseline_quality(clean_res)

    report_res = task_generate_baseline_report(eval_res, quality_res)

    summarize_baseline_run(
        ingest_info=ingest_res,
        clean_info=clean_res,
        eval_info=eval_res,
        quality_info=quality_res,
        report_info=report_res,
    )


dag_obj = day10_baseline_pipeline_dag()
