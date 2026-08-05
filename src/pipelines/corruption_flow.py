from __future__ import annotations

from core.config import load_settings
from core.utils import read_json
from pipelines.phase1 import main as run_phase1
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


def _ensure_baseline() -> None:
    settings = load_settings()
    required = (
        settings.paths.clean_json,
        settings.paths.raw_records_json,
        settings.paths.eval_testset,
        settings.paths.baseline_metrics,
    )
    if not all(path.exists() for path in required):
        print("Baseline artifacts are incomplete; running Phase 1 first.")
        run_phase1()


def main() -> None:
    """Run corruption, impact evaluation, raw-snapshot repair, and comparison using task functions."""
    _ensure_baseline()
    settings = load_settings()

    corrupt_info = corrupt_dataset(settings)
    corrupted_index_info = build_corrupted_index(settings)
    corrupted_eval_info = evaluate_corrupted(settings)
    corrupted_quality_info = check_corrupted_quality(settings)

    repair_info = repair_dataset_from_raw(settings)
    repaired_index_info = build_repaired_index(settings)
    repaired_eval_info = evaluate_repaired(settings)
    repaired_quality_info = check_repaired_quality(settings)

    comparison_info = generate_comparison_report(settings)

    baseline_metrics = read_json(settings.paths.baseline_metrics)

    print("Corruption flow completed.")
    for metric in (
        "retrieval_hit_rate",
        "mean_token_f1",
        "judge_accuracy",
        "mean_judge_score",
    ):
        baseline = float(baseline_metrics.get(metric, 0.0))
        corrupted = float(corrupted_eval_info["metrics_summary"].get(metric, 0.0))
        repaired = float(repaired_eval_info["metrics_summary"].get(metric, 0.0))
        print(
            f"{metric}: baseline={baseline:.4f}, "
            f"corrupted={corrupted:.4f}, repaired={repaired:.4f}"
        )
    print(f"Corrupted quality: {corrupted_quality_info['quality_summary']['status']}")
    print(f"Repaired quality: {repaired_quality_info['quality_summary']['status']}")
    print(f"Report: {comparison_info['report_path']}")
