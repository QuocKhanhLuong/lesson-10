from __future__ import annotations

from core.config import load_settings
from pipelines.tasks import (
    build_baseline_index,
    check_baseline_quality,
    clean_raw_data,
    evaluate_baseline,
    generate_baseline_report,
    ingest_raw_data,
    prepare_evaluation_set,
)


def main() -> None:
    """Run the clean baseline pipeline end-to-end using task functions."""
    settings = load_settings()

    ingest_info = ingest_raw_data(settings)
    clean_info = clean_raw_data(settings)
    index_info = build_baseline_index(settings)
    testset_info = prepare_evaluation_set(settings)
    eval_info = evaluate_baseline(settings)
    quality_info = check_baseline_quality(settings)
    report_info = generate_baseline_report(settings)

    print("Phase 1 completed.")
    print(f"Raw records: {ingest_info['record_count']}")
    print(f"Clean records: {clean_info['row_count']}")
    print(f"Evaluation samples: {eval_info['metrics_summary']['samples']}")
    print(f"Retrieval hit rate: {eval_info['metrics_summary']['retrieval_hit_rate']:.4f}")
    print(f"Mean token F1: {eval_info['metrics_summary']['mean_token_f1']:.4f}")
    print(f"Quality status: {quality_info['quality_summary']['status']}")
    print(f"Freshness status: {'fresh' if quality_info['freshness_summary']['is_fresh'] else 'stale'}")
    print(f"Report: {report_info['report_path']}")
