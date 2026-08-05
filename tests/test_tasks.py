from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from core.config import Paths, Settings
from core.utils import write_json
import pipelines.corruption_flow as corruption_flow
import pipelines.phase1 as phase1
from pipelines.tasks import (
    build_baseline_index,
    build_corrupted_index,
    build_repaired_index,
    check_baseline_quality,
    check_corrupted_quality,
    check_repaired_quality,
    clean_raw_data,
    corrupt_dataset,
    evaluate_baseline,
    evaluate_corrupted,
    evaluate_repaired,
    generate_baseline_report,
    generate_comparison_report,
    ingest_raw_data,
    prepare_evaluation_set,
    repair_dataset_from_raw,
)


@pytest.fixture
def mock_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    quality_dir = data_dir / "quality"
    paths = Paths(
        project_dir=tmp_path,
        workspace_dir=tmp_path,
        raw_api_response=data_dir / "raw" / "crossref_response.json",
        raw_records_json=data_dir / "raw" / "crossref_records.json",
        clean_csv=data_dir / "clean" / "papers_clean.csv",
        clean_json=data_dir / "clean" / "papers_clean.json",
        chroma_dir=data_dir / "chroma",
        embeddings_json=data_dir / "embeddings" / "papers_embeddings.json",
        corrupted_clean_csv=data_dir / "clean" / "papers_clean_corrupted.csv",
        corrupted_clean_json=data_dir / "clean" / "papers_clean_corrupted.json",
        corrupted_embeddings_json=data_dir / "embeddings" / "papers_embeddings_corrupted.json",
        repaired_clean_csv=data_dir / "clean" / "papers_clean_repaired.csv",
        repaired_clean_json=data_dir / "clean" / "papers_clean_repaired.json",
        repaired_embeddings_json=data_dir / "embeddings" / "papers_embeddings_repaired.json",
        eval_testset=data_dir / "eval" / "test_set.json",
        baseline_metrics=data_dir / "results" / "baseline_metrics.json",
        baseline_answers=data_dir / "results" / "baseline_answers.json",
        demo_answers=data_dir / "results" / "agent_demo_answers.json",
        quality_dir=quality_dir,
        gx_dir=quality_dir / "gx",
        freshness_report=quality_dir / "freshness_report.json",
        baseline_report=data_dir / "reports" / "phase1_report.md",
        corruption_log=data_dir / "results" / "corruption_log.json",
        corrupted_metrics=data_dir / "results" / "corrupted_metrics.json",
        corrupted_answers=data_dir / "results" / "corrupted_answers.json",
        repaired_metrics=data_dir / "results" / "repaired_metrics.json",
        repaired_answers=data_dir / "results" / "repaired_answers.json",
        comparison_report=data_dir / "reports" / "corruption_report.md",
    )
    return Settings(
        llm_provider="gemini",
        model_name="gemini-2.5-flash",
        google_api_key="test-key",
        openai_api_key=None,
        anthropic_api_key=None,
        openrouter_api_key=None,
        openrouter_base_url="",
        ollama_base_url="",
        custom_llm_api_key=None,
        custom_llm_base_url=None,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        baseline_collection_name="papers-baseline",
        corrupted_collection_name="papers-corrupted",
        repaired_collection_name="papers-repaired",
        source_api="Crossref REST API",
        source_query="test query",
        source_filter="has-abstract:true",
        max_results=10,
        top_k=2,
        freshness_threshold_days=180,
        refresh_source=False,
        refresh_test_set=False,
        paths=paths,
    )


def test_missing_artifacts_raise_explicit_errors(mock_settings: Settings):
    """Verify that tasks raise explicit FileNotFoundError when expected input files are missing."""
    with pytest.raises(FileNotFoundError, match="Required raw snapshot missing"):
        clean_raw_data(mock_settings)

    with pytest.raises(FileNotFoundError, match="Cleaned dataset missing"):
        build_baseline_index(mock_settings)

    with pytest.raises(FileNotFoundError, match="Cleaned dataset missing"):
        prepare_evaluation_set(mock_settings)

    with pytest.raises(FileNotFoundError, match="Embedding manifest missing"):
        evaluate_baseline(mock_settings)

    with pytest.raises(FileNotFoundError, match="Cleaned dataset missing"):
        check_baseline_quality(mock_settings)

    with pytest.raises(FileNotFoundError, match="Baseline metrics missing"):
        generate_baseline_report(mock_settings)

    with pytest.raises(FileNotFoundError, match="Baseline clean dataset missing"):
        corrupt_dataset(mock_settings)

    with pytest.raises(FileNotFoundError, match="Corrupted dataset missing"):
        build_corrupted_index(mock_settings)

    with pytest.raises(FileNotFoundError, match="Corrupted embedding manifest missing"):
        evaluate_corrupted(mock_settings)

    with pytest.raises(FileNotFoundError, match="Corrupted dataset missing"):
        check_corrupted_quality(mock_settings)

    with pytest.raises(FileNotFoundError, match="Required raw snapshot missing"):
        repair_dataset_from_raw(mock_settings)

    with pytest.raises(FileNotFoundError, match="Repaired clean dataset missing"):
        build_repaired_index(mock_settings)

    with pytest.raises(FileNotFoundError, match="Repaired embedding manifest missing"):
        evaluate_repaired(mock_settings)

    with pytest.raises(FileNotFoundError, match="Repaired clean dataset missing"):
        check_repaired_quality(mock_settings)

    with pytest.raises(FileNotFoundError, match="Baseline metrics missing"):
        generate_comparison_report(mock_settings)


def test_empty_dataset_raises_explicit_errors(mock_settings: Settings, monkeypatch: pytest.MonkeyPatch):
    """Verify that tasks raise explicit errors when dataset artifacts are empty."""
    # Write empty raw records
    write_json(mock_settings.paths.raw_records_json, [])
    monkeypatch.setattr("pipelines.tasks.build_clean_dataframe", lambda records, run_date: __import__("pandas").DataFrame())

    with pytest.raises(ValueError, match="Cleaning produced zero records"):
        clean_raw_data(mock_settings)


def test_task_contracts_and_file_persistence(mock_settings: Settings, monkeypatch: pytest.MonkeyPatch):
    """Verify return dictionaries expose predictable contracts without large payloads, and files are persisted."""

    sample_raw_records = [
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

    def mock_fetch_source(s):
        write_json(s.paths.raw_records_json, sample_raw_records)
        return [
            __import__("ingestion.crossref", fromlist=["PaperRecord"]).PaperRecord(
                paper_id=item["paper_id"],
                title=item["title"],
                summary=item["summary"],
                authors=item["authors"],
                categories=item["categories"],
                primary_category=item["primary_category"],
                published=item["published"],
                updated=item["updated"],
                abs_url=item["abs_url"],
                pdf_url=item["pdf_url"],
                comment=item["comment"],
            )
            for item in sample_raw_records
        ]



    # Ingestion task test
    monkeypatch.setattr("pipelines.tasks.fetch_source_records", mock_fetch_source)

    ingest_res = ingest_raw_data(mock_settings)
    assert isinstance(ingest_res, dict)
    assert "dataframe" not in ingest_res
    assert ingest_res["record_count"] == 6

    assert ingest_res["raw_records_path"] == str(mock_settings.paths.raw_records_json)
    assert mock_settings.paths.raw_records_json.exists()

    # Cleaning task test
    clean_res = clean_raw_data(mock_settings)
    assert isinstance(clean_res, dict)
    assert "dataframe" not in clean_res
    assert clean_res["row_count"] > 0
    assert mock_settings.paths.clean_json.exists()
    assert mock_settings.paths.clean_csv.exists()

    # Mock Index and Eval
    mock_index_obj = MagicMock()
    mock_index_obj.collection_name = "papers-baseline"
    mock_index_obj.documents = [{"id": "doc1"}]
    monkeypatch.setattr("pipelines.tasks.LocalEmbeddingIndex.build", lambda df, settings, embeddings_output_path: mock_index_obj)
    monkeypatch.setattr("pipelines.tasks.LocalEmbeddingIndex.load", lambda settings, embeddings_path: mock_index_obj)

    # Write dummy manifest so build_baseline_index finds it
    write_json(mock_settings.paths.embeddings_json, {"collection_name": "papers-baseline", "documents": []})

    baseline_idx_res = build_baseline_index(mock_settings)
    assert isinstance(baseline_idx_res, dict)
    assert baseline_idx_res["collection_name"] == "papers-baseline"

    # Test evaluation set prep
    sample_eval_set = [
        {
            "id": "q1",
            "question_type": "summary",
            "question": "What is paper 1 about?",
            "ground_truth": "Answer 1",
            "ground_truth_doc_ids": ["10.1234/test.1"],
        }
    ]
    def mock_build_test_set(df, path):
        write_json(path, sample_eval_set)
        return sample_eval_set

    monkeypatch.setattr("pipelines.tasks.build_test_set", mock_build_test_set)

    testset_res = prepare_evaluation_set(mock_settings)
    assert isinstance(testset_res, dict)
    assert testset_res["sample_count"] == 1
    assert testset_res["status"] == "generated"
    assert mock_settings.paths.eval_testset.exists()

    # Mock evaluate_pipeline
    mock_eval_bundle = MagicMock()
    mock_eval_bundle.summary = {
        "samples": 1,
        "retrieval_hit_rate": 1.0,
        "mean_token_f1": 0.9,
        "judge_accuracy": 1.0,
        "mean_judge_score": 4.5,
    }
    monkeypatch.setattr("pipelines.tasks.evaluate_pipeline", lambda settings, index, test_set_path, metrics_output_path, answers_output_path: mock_eval_bundle)

    eval_res = evaluate_baseline(mock_settings)
    assert isinstance(eval_res, dict)
    assert eval_res["metrics_summary"]["samples"] == 1

    # Mock quality & freshness checks
    monkeypatch.setattr("pipelines.tasks.run_data_quality_checks", lambda df, settings, report_name: {"status": "SUCCESS", "success": True})
    monkeypatch.setattr("pipelines.tasks.build_freshness_report", lambda df, settings, report_path: {"is_fresh": True, "freshest_date": "2025-01-01"})

    quality_res = check_baseline_quality(mock_settings)
    assert isinstance(quality_res, dict)
    assert quality_res["quality_summary"]["status"] == "SUCCESS"

    # Write dummy baseline metrics so report generator finds it
    write_json(mock_settings.paths.baseline_metrics, mock_eval_bundle.summary)
    write_json(mock_settings.paths.quality_dir / "baseline_quality.json", {"status": "SUCCESS"})
    write_json(mock_settings.paths.freshness_report, {"is_fresh": True})

    from retrieval.qa import AnswerResult
    monkeypatch.setattr("pipelines.tasks.generate_phase1_report", lambda path, source_summary, metrics, quality, freshness: None)
    monkeypatch.setattr("pipelines.tasks.answer_question", lambda q, settings, index: AnswerResult(question=q, answer="ans", retrieved_doc_ids=[], retrieved_contexts=[], retrieved_titles=[]))



    report_res = generate_baseline_report(mock_settings)
    assert isinstance(report_res, dict)
    assert report_res["report_path"] == str(mock_settings.paths.baseline_report)

    # Test Corruption Task
    corrupt_res = corrupt_dataset(mock_settings)
    assert isinstance(corrupt_res, dict)
    assert mock_settings.paths.corrupted_clean_json.exists()

    # Corrupted index & eval
    write_json(mock_settings.paths.corrupted_embeddings_json, {"collection_name": "papers-corrupted", "documents": []})
    corrupted_idx_res = build_corrupted_index(mock_settings)
    assert isinstance(corrupted_idx_res, dict)

    corrupted_eval_res = evaluate_corrupted(mock_settings)
    assert isinstance(corrupted_eval_res, dict)

    corrupted_qual_res = check_corrupted_quality(mock_settings)
    assert isinstance(corrupted_qual_res, dict)

    # Test Repair Task
    repaired_res = repair_dataset_from_raw(mock_settings)
    assert isinstance(repaired_res, dict)
    assert mock_settings.paths.repaired_clean_json.exists()

    write_json(mock_settings.paths.repaired_embeddings_json, {"collection_name": "papers-repaired", "documents": []})
    repaired_idx_res = build_repaired_index(mock_settings)
    assert isinstance(repaired_idx_res, dict)

    repaired_eval_res = evaluate_repaired(mock_settings)
    assert isinstance(repaired_eval_res, dict)

    repaired_qual_res = check_repaired_quality(mock_settings)
    assert isinstance(repaired_qual_res, dict)

    # Write metrics & reports for comparison report task
    write_json(mock_settings.paths.corrupted_metrics, mock_eval_bundle.summary)
    write_json(mock_settings.paths.repaired_metrics, mock_eval_bundle.summary)
    write_json(mock_settings.paths.quality_dir / "corrupted_quality.json", {"status": "SUCCESS"})
    write_json(mock_settings.paths.quality_dir / "repaired_quality.json", {"status": "SUCCESS"})
    write_json(mock_settings.paths.quality_dir / "freshness_corrupted.json", {"is_fresh": True})
    write_json(mock_settings.paths.quality_dir / "freshness_repaired.json", {"is_fresh": True})

    monkeypatch.setattr("pipelines.tasks.generate_corruption_report", lambda *args, **kwargs: None)

    comparison_res = generate_comparison_report(mock_settings)
    assert isinstance(comparison_res, dict)
    assert comparison_res["report_path"] == str(mock_settings.paths.comparison_report)


def test_cli_calls_task_functions(mock_settings: Settings, monkeypatch: pytest.MonkeyPatch):
    """Verify phase1 and corruption_flow CLI main() invoke task functions."""
    monkeypatch.setattr("pipelines.phase1.load_settings", lambda: mock_settings)
    monkeypatch.setattr("pipelines.corruption_flow.load_settings", lambda: mock_settings)

    called_tasks = []

    def make_task_stub(name, ret_dict):
        def stub(settings=None):
            called_tasks.append(name)
            return ret_dict
        return stub

    dummy_summary = {"samples": 1, "retrieval_hit_rate": 1.0, "mean_token_f1": 0.9}
    dummy_qual = {"status": "SUCCESS"}
    dummy_fresh = {"is_fresh": True}

    monkeypatch.setattr(phase1, "ingest_raw_data", make_task_stub("ingest_raw_data", {"record_count": 1}))
    monkeypatch.setattr(phase1, "clean_raw_data", make_task_stub("clean_raw_data", {"row_count": 1}))
    monkeypatch.setattr(phase1, "build_baseline_index", make_task_stub("build_baseline_index", {}))
    monkeypatch.setattr(phase1, "prepare_evaluation_set", make_task_stub("prepare_evaluation_set", {}))
    monkeypatch.setattr(phase1, "evaluate_baseline", make_task_stub("evaluate_baseline", {"metrics_summary": dummy_summary}))
    monkeypatch.setattr(phase1, "check_baseline_quality", make_task_stub("check_baseline_quality", {"quality_summary": dummy_qual, "freshness_summary": dummy_fresh}))
    monkeypatch.setattr(phase1, "generate_baseline_report", make_task_stub("generate_baseline_report", {"report_path": "rep.md"}))

    phase1.main()

    expected_phase1_tasks = [
        "ingest_raw_data",
        "clean_raw_data",
        "build_baseline_index",
        "prepare_evaluation_set",
        "evaluate_baseline",
        "check_baseline_quality",
        "generate_baseline_report",
    ]
    assert called_tasks == expected_phase1_tasks

    called_tasks.clear()

    # Ensure baseline artifacts pretend to exist for corruption flow
    write_json(mock_settings.paths.baseline_metrics, dummy_summary)
    mock_settings.paths.clean_json.parent.mkdir(parents=True, exist_ok=True)
    mock_settings.paths.raw_records_json.parent.mkdir(parents=True, exist_ok=True)
    mock_settings.paths.eval_testset.parent.mkdir(parents=True, exist_ok=True)
    mock_settings.paths.baseline_metrics.parent.mkdir(parents=True, exist_ok=True)
    mock_settings.paths.clean_json.touch()
    mock_settings.paths.raw_records_json.touch()
    mock_settings.paths.eval_testset.touch()
    mock_settings.paths.baseline_metrics.touch()

    monkeypatch.setattr(corruption_flow, "corrupt_dataset", make_task_stub("corrupt_dataset", {}))
    monkeypatch.setattr(corruption_flow, "build_corrupted_index", make_task_stub("build_corrupted_index", {}))
    monkeypatch.setattr(corruption_flow, "evaluate_corrupted", make_task_stub("evaluate_corrupted", {"metrics_summary": dummy_summary}))
    monkeypatch.setattr(corruption_flow, "check_corrupted_quality", make_task_stub("check_corrupted_quality", {"quality_summary": dummy_qual}))
    monkeypatch.setattr(corruption_flow, "repair_dataset_from_raw", make_task_stub("repair_dataset_from_raw", {}))
    monkeypatch.setattr(corruption_flow, "build_repaired_index", make_task_stub("build_repaired_index", {}))
    monkeypatch.setattr(corruption_flow, "evaluate_repaired", make_task_stub("evaluate_repaired", {"metrics_summary": dummy_summary}))
    monkeypatch.setattr(corruption_flow, "check_repaired_quality", make_task_stub("check_repaired_quality", {"quality_summary": dummy_qual}))
    monkeypatch.setattr(corruption_flow, "generate_comparison_report", make_task_stub("generate_comparison_report", {"report_path": "comp.md"}))

    corruption_flow.main()

    expected_corruption_tasks = [
        "corrupt_dataset",
        "build_corrupted_index",
        "evaluate_corrupted",
        "check_corrupted_quality",
        "repair_dataset_from_raw",
        "build_repaired_index",
        "evaluate_repaired",
        "check_repaired_quality",
        "generate_comparison_report",
    ]
    assert called_tasks == expected_corruption_tasks
