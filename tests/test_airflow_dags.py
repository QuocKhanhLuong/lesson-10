from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock
import pytest

from airflow.models import DagBag

from core.config import Paths, Settings
from core.utils import write_json
from pipelines.tasks import (
    corrupt_dataset,
    evaluate_corrupted,
    evaluate_repaired,
    repair_dataset_from_raw,
)


@pytest.fixture(scope="session")
def dag_bag() -> DagBag:
    dag_folder = Path(__file__).resolve().parents[1] / "airflow" / "dags"
    os.environ["AIRFLOW_HOME"] = str(Path(__file__).resolve().parents[1] / "airflow")
    os.environ["AIRFLOW__CORE__LOAD_EXAMPLES"] = "False"
    return DagBag(dag_folder=str(dag_folder), include_examples=False)



def test_airflow_dags_import_without_errors(dag_bag: DagBag):
    """Verify that all Airflow DAG files import cleanly without errors."""
    assert len(dag_bag.import_errors) == 0, f"DAG import errors found: {dag_bag.import_errors}"


def test_expected_dag_ids_exist(dag_bag: DagBag):
    """Verify expected DAG IDs exist in DagBag."""
    expected_ids = {
        "day10_airflow_smoke_test",
        "day10_baseline_pipeline",
        "day10_corruption_repair_pipeline",
    }
    assert expected_ids.issubset(set(dag_bag.dag_ids))


def test_baseline_dag_tasks_and_dependencies(dag_bag: DagBag):
    """Verify baseline DAG contains expected tasks and dependencies."""
    dag = dag_bag.dags.get("day10_baseline_pipeline")
    assert dag is not None

    expected_tasks = {
        "task_ingest_raw_data",
        "task_clean_raw_data",
        "task_build_baseline_index",
        "task_prepare_evaluation_set",
        "task_evaluate_baseline",
        "task_check_baseline_quality",
        "task_generate_baseline_report",
        "summarize_baseline_run",
    }
    assert expected_tasks == set(dag.task_dict.keys())

    clean_task = dag.get_task("task_clean_raw_data")
    downstream_ids = {t.task_id for t in clean_task.downstream_list}
    assert "task_build_baseline_index" in downstream_ids
    assert "task_prepare_evaluation_set" in downstream_ids
    assert "task_check_baseline_quality" in downstream_ids


def test_corruption_dag_tasks_and_dependencies(dag_bag: DagBag):
    """Verify corruption DAG contains expected tasks and dependencies."""
    dag = dag_bag.dags.get("day10_corruption_repair_pipeline")
    assert dag is not None


    expected_tasks = {
        "verify_baseline_artifacts",
        "task_corrupt_dataset",
        "task_build_corrupted_index",
        "task_evaluate_corrupted",
        "task_check_corrupted_quality",
        "task_repair_dataset_from_raw",
        "task_build_repaired_index",
        "task_evaluate_repaired",
        "task_check_repaired_quality",
        "task_generate_comparison_report",
        "summarize_corruption_run",
    }
    assert expected_tasks == set(dag.task_dict.keys())

    verify_task = dag.get_task("verify_baseline_artifacts")
    downstream_ids = {t.task_id for t in verify_task.downstream_list}
    assert "task_corrupt_dataset" in downstream_ids
    assert "task_repair_dataset_from_raw" in downstream_ids


def test_corruption_reuses_baseline_test_set_and_repair_uses_raw(mock_settings: Settings, monkeypatch: pytest.MonkeyPatch):
    """Verify evaluation of corrupted/repaired uses baseline test set, and repair loads raw snapshot."""
    sample_raw = [
        {
            "paper_id": f"10.1234/test.{i}",
            "title": f"Test Paper {i}",
            "summary": f"This is a detailed abstract for test paper {i} that has sufficient summary length for cleaning rules.",
            "authors": ["John Doe"],
            "categories": ["computer science"],
            "primary_category": "computer science",
            "published": "2025-01-01",
            "updated": "2025-01-01",
            "abs_url": f"https://doi.org/10.1234/test.{i}",
            "pdf_url": "",
            "comment": "Test Comment",
        }
        for i in range(1, 7)
    ]
    write_json(mock_settings.paths.raw_records_json, sample_raw)
    write_json(mock_settings.paths.clean_json, sample_raw)
    write_json(mock_settings.paths.corrupted_clean_json, sample_raw)
    write_json(mock_settings.paths.eval_testset, [{"id": "q1", "question": "Q1"}])
    write_json(mock_settings.paths.corrupted_embeddings_json, {"collection_name": "papers-corrupted", "documents": []})

    eval_calls = []

    def mock_eval_pipeline(settings, index, test_set_path, metrics_output_path, answers_output_path):
        eval_calls.append((test_set_path, metrics_output_path))
        bundle = MagicMock()
        bundle.summary = {"samples": 1}
        return bundle

    monkeypatch.setattr("pipelines.tasks.evaluate_pipeline", mock_eval_pipeline)
    monkeypatch.setattr("pipelines.tasks.LocalEmbeddingIndex.load", lambda s, p: MagicMock())

    evaluate_corrupted(mock_settings)


    # Confirm test_set_path used is the baseline test set
    assert eval_calls[0][0] == mock_settings.paths.eval_testset

    # Verify repair task loads from raw_records_json
    repair_res = repair_dataset_from_raw(mock_settings)
    assert isinstance(repair_res, dict)
    assert repair_res["row_count"] == 6
    assert mock_settings.paths.repaired_clean_json.exists()


def test_no_task_returns_large_payloads(mock_settings: Settings):
    """Verify task return dictionaries contain no DataFrames or large payloads."""
    sample_raw = [
        {
            "paper_id": f"10.1234/test.{i}",
            "title": f"Test Paper {i}",
            "summary": f"This is a detailed abstract for test paper {i} that has sufficient summary length for cleaning rules.",
            "authors": ["John Doe"],
            "categories": ["computer science"],
            "primary_category": "computer science",
            "published": "2025-01-01",
            "updated": "2025-01-01",
            "abs_url": f"https://doi.org/10.1234/test.{i}",
            "pdf_url": "",
            "comment": "Test Comment",
        }
        for i in range(1, 7)
    ]
    write_json(mock_settings.paths.raw_records_json, sample_raw)
    from pipelines.tasks import clean_raw_data
    clean_raw_data(mock_settings)

    corrupt_res = corrupt_dataset(mock_settings)
    for key, val in corrupt_res.items():
        assert not hasattr(val, "to_dict")  # Not a DataFrame
        assert not isinstance(val, (list, set))  # Not a large collection payload

