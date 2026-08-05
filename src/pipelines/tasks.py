from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any

import pandas as pd

from core.config import Settings, load_settings
from core.utils import now_utc, read_json, write_csv, write_json
from evaluation.metrics import evaluate_pipeline
from evaluation.testset import build_test_set
from ingestion.cleaning import build_clean_dataframe
from ingestion.corruption import corrupt_clean_dataframe
from ingestion.crossref import fetch_source_records, load_raw_records
from observability.quality import build_freshness_report, run_data_quality_checks
from observability.reporting import generate_corruption_report, generate_phase1_report
from retrieval.index import LocalEmbeddingIndex
from retrieval.qa import answer_question


def _dataframe_records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def ingest_raw_data(settings: Settings | None = None) -> dict[str, Any]:
    """Fetch or load cached raw Crossref records and persist to snapshot.

    Returns small metadata dict containing raw artifact paths, source mode, and record count.
    """
    settings = settings or load_settings()

    if settings.paths.raw_records_json.exists() and not settings.refresh_source:
        raw_records = load_raw_records(settings.paths.raw_records_json)
        source_mode = "cached raw snapshot"
    else:
        raw_records = fetch_source_records(settings)
        source_mode = "Crossref API"

    if not settings.paths.raw_records_json.exists():
        raise FileNotFoundError(f"Required raw records file was not created: {settings.paths.raw_records_json}")

    return {
        "raw_records_path": str(settings.paths.raw_records_json),
        "raw_response_path": str(settings.paths.raw_api_response),
        "source_mode": source_mode,
        "record_count": len(raw_records),
    }


def clean_raw_data(settings: Settings | None = None) -> dict[str, Any]:
    """Read raw records from JSON snapshot, clean, and save CSV/JSON artifacts.

    Returns metadata with clean artifact paths and row count.
    """
    settings = settings or load_settings()

    if not settings.paths.raw_records_json.exists():
        raise FileNotFoundError(f"Required raw snapshot missing: {settings.paths.raw_records_json}")

    raw_records = load_raw_records(settings.paths.raw_records_json)
    clean_df = build_clean_dataframe(raw_records, run_date=now_utc())

    if clean_df.empty:
        raise ValueError("Cleaning produced zero records; inspect raw artifacts and filtering rules.")

    write_csv(clean_df, settings.paths.clean_csv)
    write_json(settings.paths.clean_json, _dataframe_records(clean_df))

    return {
        "clean_csv_path": str(settings.paths.clean_csv),
        "clean_json_path": str(settings.paths.clean_json),
        "row_count": len(clean_df),
    }


def build_baseline_index(settings: Settings | None = None) -> dict[str, Any]:
    """Build baseline ChromaDB vector collection from clean dataset artifacts.

    Returns metadata containing embedding manifest path, collection name, and document count.
    """
    settings = settings or load_settings()

    if not settings.paths.clean_json.exists():
        raise FileNotFoundError(f"Cleaned dataset missing before building baseline index: {settings.paths.clean_json}")

    clean_payload = read_json(settings.paths.clean_json)
    clean_df = pd.DataFrame(clean_payload)
    if clean_df.empty:
        raise ValueError("Cleaned dataset is empty before building baseline index.")

    index = LocalEmbeddingIndex.build(
        clean_df,
        settings=settings,
        embeddings_output_path=settings.paths.embeddings_json,
    )

    if not settings.paths.embeddings_json.exists():
        raise FileNotFoundError(f"Embedding manifest missing: {settings.paths.embeddings_json}")

    return {
        "manifest_path": str(settings.paths.embeddings_json),
        "collection_name": index.collection_name,
        "document_count": len(index.documents),
    }


def prepare_evaluation_set(settings: Settings | None = None) -> dict[str, Any]:
    """Reuse existing or generate a new deterministic evaluation test set.

    Returns metadata containing testset path, sample count, and reuse/generated status.
    """
    settings = settings or load_settings()

    if not settings.paths.clean_json.exists():
        raise FileNotFoundError(f"Cleaned dataset missing before preparing evaluation set: {settings.paths.clean_json}")

    clean_payload = read_json(settings.paths.clean_json)
    clean_df = pd.DataFrame(clean_payload)
    if clean_df.empty:
        raise ValueError("Cleaned dataset is empty before preparing evaluation set.")

    if settings.paths.eval_testset.exists() and not settings.refresh_test_set:
        test_set = read_json(settings.paths.eval_testset)
        status = "reused"
    else:
        test_set = build_test_set(clean_df, settings.paths.eval_testset)
        status = "generated"

    if not test_set:
        raise ValueError("Evaluation test set is empty.")

    return {
        "testset_path": str(settings.paths.eval_testset),
        "sample_count": len(test_set),
        "status": status,
    }


def evaluate_baseline(settings: Settings | None = None) -> dict[str, Any]:
    """Evaluate baseline RAG index using the persisted evaluation test set.

    Returns metadata containing metrics summary, metrics file path, and answers file path.
    """
    settings = settings or load_settings()

    if not settings.paths.embeddings_json.exists():
        raise FileNotFoundError(f"Embedding manifest missing before baseline evaluation: {settings.paths.embeddings_json}")
    if not settings.paths.eval_testset.exists():
        raise FileNotFoundError(f"Evaluation test set missing before baseline evaluation: {settings.paths.eval_testset}")

    index = LocalEmbeddingIndex.load(settings, settings.paths.embeddings_json)
    evaluation = evaluate_pipeline(
        settings=settings,
        index=index,
        test_set_path=settings.paths.eval_testset,
        metrics_output_path=settings.paths.baseline_metrics,
        answers_output_path=settings.paths.baseline_answers,
    )

    return {
        "metrics_summary": evaluation.summary,
        "metrics_path": str(settings.paths.baseline_metrics),
        "answers_path": str(settings.paths.baseline_answers),
    }


def check_baseline_quality(settings: Settings | None = None) -> dict[str, Any]:
    """Run data quality checks and freshness analysis on baseline clean data.

    Returns quality summary, freshness summary, and report paths.
    """
    settings = settings or load_settings()

    if not settings.paths.clean_json.exists():
        raise FileNotFoundError(f"Cleaned dataset missing before baseline quality check: {settings.paths.clean_json}")

    clean_payload = read_json(settings.paths.clean_json)
    clean_df = pd.DataFrame(clean_payload)
    if clean_df.empty:
        raise ValueError("Cleaned dataset is empty before baseline quality check.")

    quality = run_data_quality_checks(
        clean_df,
        settings=settings,
        report_name="baseline_quality.json",
    )
    freshness = build_freshness_report(
        clean_df,
        settings=settings,
        report_path=settings.paths.freshness_report,
    )

    return {
        "quality_summary": quality,
        "freshness_summary": freshness,
        "quality_report_path": str(settings.paths.quality_dir / "baseline_quality.json"),
        "freshness_report_path": str(settings.paths.freshness_report),
    }


def generate_baseline_report(settings: Settings | None = None) -> dict[str, Any]:
    """Generate Phase 1 baseline report and optional agent demo answers.

    Returns report path and demo answers path.
    """
    settings = settings or load_settings()

    quality_path = settings.paths.quality_dir / "baseline_quality.json"

    if not settings.paths.baseline_metrics.exists():
        raise FileNotFoundError(f"Baseline metrics missing before generating report: {settings.paths.baseline_metrics}")
    if not quality_path.exists():
        raise FileNotFoundError(f"Baseline quality report missing before generating report: {quality_path}")
    if not settings.paths.freshness_report.exists():
        raise FileNotFoundError(f"Baseline freshness report missing before generating report: {settings.paths.freshness_report}")

    baseline_metrics = read_json(settings.paths.baseline_metrics)
    quality = read_json(quality_path)
    freshness = read_json(settings.paths.freshness_report)

    raw_count = len(read_json(settings.paths.raw_records_json)) if settings.paths.raw_records_json.exists() else 0
    clean_count = len(read_json(settings.paths.clean_json)) if settings.paths.clean_json.exists() else 0

    source_mode = (
        "cached raw snapshot"
        if (settings.paths.raw_records_json.exists() and not settings.refresh_source)
        else "Crossref API"
    )

    source_summary = {
        "source": settings.source_api,
        "source_mode": source_mode,
        "query": settings.source_query,
        "filter": settings.source_filter,
        "raw_records": raw_count,
        "clean_records": clean_count,
        "raw_response_path": str(settings.paths.raw_api_response),
        "raw_records_path": str(settings.paths.raw_records_json),
        "clean_csv_path": str(settings.paths.clean_csv),
        "clean_json_path": str(settings.paths.clean_json),
    }

    generate_phase1_report(
        settings.paths.baseline_report,
        source_summary=source_summary,
        metrics=baseline_metrics,
        quality=quality,
        freshness=freshness,
    )

    demo_answers_path = None
    if settings.paths.eval_testset.exists() and settings.paths.embeddings_json.exists():
        index = LocalEmbeddingIndex.load(settings, settings.paths.embeddings_json)
        test_set = read_json(settings.paths.eval_testset)
        demo_answers = []
        for item in test_set[: min(4, len(test_set))]:
            result = answer_question(item["question"], settings=settings, index=index)
            demo_answers.append(
                {
                    **asdict(result),
                    "ground_truth": item["ground_truth"],
                    "ground_truth_doc_ids": item["ground_truth_doc_ids"],
                }
            )
        write_json(settings.paths.demo_answers, demo_answers)
        demo_answers_path = str(settings.paths.demo_answers)

    return {
        "report_path": str(settings.paths.baseline_report),
        "demo_answers_path": demo_answers_path,
    }


def corrupt_dataset(settings: Settings | None = None) -> dict[str, Any]:
    """Inject synthetic errors into the baseline clean dataset.

    Returns metadata containing corrupted CSV/JSON paths, log path, and row count.
    """
    settings = settings or load_settings()

    if not settings.paths.clean_json.exists():
        raise FileNotFoundError(f"Baseline clean dataset missing before corruption: {settings.paths.clean_json}")

    clean_payload = read_json(settings.paths.clean_json)
    clean_df = pd.DataFrame(clean_payload)
    if clean_df.empty:
        raise ValueError("Baseline clean dataset is empty before corruption.")

    corrupted_df = corrupt_clean_dataframe(
        clean_df,
        output_log_path=settings.paths.corruption_log,
    )
    write_csv(corrupted_df, settings.paths.corrupted_clean_csv)
    write_json(settings.paths.corrupted_clean_json, _dataframe_records(corrupted_df))

    return {
        "corrupted_csv_path": str(settings.paths.corrupted_clean_csv),
        "corrupted_json_path": str(settings.paths.corrupted_clean_json),
        "corruption_log_path": str(settings.paths.corruption_log),
        "row_count": len(corrupted_df),
    }


def build_corrupted_index(settings: Settings | None = None) -> dict[str, Any]:
    """Build ChromaDB vector collection for the corrupted dataset.

    Returns metadata containing manifest path, collection name, and document count.
    """
    settings = settings or load_settings()

    if not settings.paths.corrupted_clean_json.exists():
        raise FileNotFoundError(f"Corrupted dataset missing before building index: {settings.paths.corrupted_clean_json}")

    corrupted_payload = read_json(settings.paths.corrupted_clean_json)
    corrupted_df = pd.DataFrame(corrupted_payload)
    if corrupted_df.empty:
        raise ValueError("Corrupted dataset is empty before building index.")

    index = LocalEmbeddingIndex.build(
        corrupted_df,
        settings=settings,
        embeddings_output_path=settings.paths.corrupted_embeddings_json,
    )

    return {
        "manifest_path": str(settings.paths.corrupted_embeddings_json),
        "collection_name": index.collection_name,
        "document_count": len(index.documents),
    }


def evaluate_corrupted(settings: Settings | None = None) -> dict[str, Any]:
    """Evaluate corrupted vector index using the evaluation test set.

    Returns metadata containing metrics summary, metrics path, and answers path.
    """
    settings = settings or load_settings()

    if not settings.paths.corrupted_embeddings_json.exists():
        raise FileNotFoundError(f"Corrupted embedding manifest missing before evaluation: {settings.paths.corrupted_embeddings_json}")
    if not settings.paths.eval_testset.exists():
        raise FileNotFoundError(f"Evaluation test set missing before corrupted evaluation: {settings.paths.eval_testset}")

    index = LocalEmbeddingIndex.load(settings, settings.paths.corrupted_embeddings_json)
    evaluation = evaluate_pipeline(
        settings=settings,
        index=index,
        test_set_path=settings.paths.eval_testset,
        metrics_output_path=settings.paths.corrupted_metrics,
        answers_output_path=settings.paths.corrupted_answers,
    )

    return {
        "metrics_summary": evaluation.summary,
        "metrics_path": str(settings.paths.corrupted_metrics),
        "answers_path": str(settings.paths.corrupted_answers),
    }


def check_corrupted_quality(settings: Settings | None = None) -> dict[str, Any]:
    """Run data quality checks and freshness analysis on corrupted data.

    Returns quality summary, freshness summary, and report paths.
    """
    settings = settings or load_settings()

    if not settings.paths.corrupted_clean_json.exists():
        raise FileNotFoundError(f"Corrupted dataset missing before quality check: {settings.paths.corrupted_clean_json}")

    corrupted_payload = read_json(settings.paths.corrupted_clean_json)
    corrupted_df = pd.DataFrame(corrupted_payload)
    if corrupted_df.empty:
        raise ValueError("Corrupted dataset is empty before quality check.")

    quality = run_data_quality_checks(
        corrupted_df,
        settings=settings,
        report_name="corrupted_quality.json",
    )
    freshness = build_freshness_report(
        corrupted_df,
        settings=settings,
        report_path=settings.paths.quality_dir / "freshness_corrupted.json",
    )

    return {
        "quality_summary": quality,
        "freshness_summary": freshness,
        "quality_report_path": str(settings.paths.quality_dir / "corrupted_quality.json"),
        "freshness_report_path": str(settings.paths.quality_dir / "freshness_corrupted.json"),
    }


def repair_dataset_from_raw(settings: Settings | None = None) -> dict[str, Any]:
    """Rebuild clean dataset from the raw snapshot artifact to repair corrupted data.

    Returns metadata containing repaired CSV/JSON paths and row count.
    """
    settings = settings or load_settings()

    if not settings.paths.raw_records_json.exists():
        raise FileNotFoundError(f"Required raw snapshot missing for repair: {settings.paths.raw_records_json}")

    raw_records = load_raw_records(settings.paths.raw_records_json)
    repaired_df = build_clean_dataframe(raw_records, run_date=now_utc())

    if repaired_df.empty:
        raise ValueError("Repair from raw records produced zero rows.")

    write_csv(repaired_df, settings.paths.repaired_clean_csv)
    write_json(settings.paths.repaired_clean_json, _dataframe_records(repaired_df))

    return {
        "repaired_csv_path": str(settings.paths.repaired_clean_csv),
        "repaired_json_path": str(settings.paths.repaired_clean_json),
        "row_count": len(repaired_df),
    }


def build_repaired_index(settings: Settings | None = None) -> dict[str, Any]:
    """Build ChromaDB vector collection for the repaired dataset.

    Returns metadata containing manifest path, collection name, and document count.
    """
    settings = settings or load_settings()

    if not settings.paths.repaired_clean_json.exists():
        raise FileNotFoundError(f"Repaired clean dataset missing before building index: {settings.paths.repaired_clean_json}")

    repaired_payload = read_json(settings.paths.repaired_clean_json)
    repaired_df = pd.DataFrame(repaired_payload)
    if repaired_df.empty:
        raise ValueError("Repaired dataset is empty before building index.")

    index = LocalEmbeddingIndex.build(
        repaired_df,
        settings=settings,
        embeddings_output_path=settings.paths.repaired_embeddings_json,
    )

    return {
        "manifest_path": str(settings.paths.repaired_embeddings_json),
        "collection_name": index.collection_name,
        "document_count": len(index.documents),
    }


def evaluate_repaired(settings: Settings | None = None) -> dict[str, Any]:
    """Evaluate repaired vector index using the evaluation test set.

    Returns metadata containing metrics summary, metrics path, and answers path.
    """
    settings = settings or load_settings()

    if not settings.paths.repaired_embeddings_json.exists():
        raise FileNotFoundError(f"Repaired embedding manifest missing before evaluation: {settings.paths.repaired_embeddings_json}")
    if not settings.paths.eval_testset.exists():
        raise FileNotFoundError(f"Evaluation test set missing before repaired evaluation: {settings.paths.eval_testset}")

    index = LocalEmbeddingIndex.load(settings, settings.paths.repaired_embeddings_json)
    evaluation = evaluate_pipeline(
        settings=settings,
        index=index,
        test_set_path=settings.paths.eval_testset,
        metrics_output_path=settings.paths.repaired_metrics,
        answers_output_path=settings.paths.repaired_answers,
    )

    return {
        "metrics_summary": evaluation.summary,
        "metrics_path": str(settings.paths.repaired_metrics),
        "answers_path": str(settings.paths.repaired_answers),
    }


def check_repaired_quality(settings: Settings | None = None) -> dict[str, Any]:
    """Run data quality checks and freshness analysis on repaired dataset.

    Returns quality summary, freshness summary, and report paths.
    """
    settings = settings or load_settings()

    if not settings.paths.repaired_clean_json.exists():
        raise FileNotFoundError(f"Repaired clean dataset missing before quality check: {settings.paths.repaired_clean_json}")

    repaired_payload = read_json(settings.paths.repaired_clean_json)
    repaired_df = pd.DataFrame(repaired_payload)
    if repaired_df.empty:
        raise ValueError("Repaired dataset is empty before quality check.")

    quality = run_data_quality_checks(
        repaired_df,
        settings=settings,
        report_name="repaired_quality.json",
    )
    freshness = build_freshness_report(
        repaired_df,
        settings=settings,
        report_path=settings.paths.quality_dir / "freshness_repaired.json",
    )

    return {
        "quality_summary": quality,
        "freshness_summary": freshness,
        "quality_report_path": str(settings.paths.quality_dir / "repaired_quality.json"),
        "freshness_report_path": str(settings.paths.quality_dir / "freshness_repaired.json"),
    }


def generate_comparison_report(settings: Settings | None = None) -> dict[str, Any]:
    """Generate final comparison markdown report comparing baseline, corrupted, and repaired datasets.

    Returns metadata containing report path.
    """
    settings = settings or load_settings()

    corrupted_quality_path = settings.paths.quality_dir / "corrupted_quality.json"
    repaired_quality_path = settings.paths.quality_dir / "repaired_quality.json"
    corrupted_freshness_path = settings.paths.quality_dir / "freshness_corrupted.json"
    repaired_freshness_path = settings.paths.quality_dir / "freshness_repaired.json"

    if not settings.paths.baseline_metrics.exists():
        raise FileNotFoundError(f"Baseline metrics missing before comparison report: {settings.paths.baseline_metrics}")
    if not settings.paths.corrupted_metrics.exists():
        raise FileNotFoundError(f"Corrupted metrics missing before comparison report: {settings.paths.corrupted_metrics}")
    if not settings.paths.repaired_metrics.exists():
        raise FileNotFoundError(f"Repaired metrics missing before comparison report: {settings.paths.repaired_metrics}")
    if not corrupted_quality_path.exists():
        raise FileNotFoundError(f"Corrupted quality report missing before comparison report: {corrupted_quality_path}")
    if not repaired_quality_path.exists():
        raise FileNotFoundError(f"Repaired quality report missing before comparison report: {repaired_quality_path}")
    if not corrupted_freshness_path.exists():
        raise FileNotFoundError(f"Corrupted freshness report missing before comparison report: {corrupted_freshness_path}")
    if not repaired_freshness_path.exists():
        raise FileNotFoundError(f"Repaired freshness report missing before comparison report: {repaired_freshness_path}")

    baseline_metrics = read_json(settings.paths.baseline_metrics)
    corrupted_metrics = read_json(settings.paths.corrupted_metrics)
    repaired_metrics = read_json(settings.paths.repaired_metrics)

    corrupted_quality = read_json(corrupted_quality_path)
    repaired_quality = read_json(repaired_quality_path)

    corrupted_freshness = read_json(corrupted_freshness_path)
    repaired_freshness = read_json(repaired_freshness_path)

    generate_corruption_report(
        settings.paths.comparison_report,
        baseline_metrics=baseline_metrics,
        corrupted_metrics=corrupted_metrics,
        repaired_metrics=repaired_metrics,
        corrupted_quality=corrupted_quality,
        repaired_quality=repaired_quality,
        corrupted_freshness=corrupted_freshness,
        repaired_freshness=repaired_freshness,
    )

    return {
        "report_path": str(settings.paths.comparison_report),
    }
