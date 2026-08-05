# Apache Airflow Local Setup Guide

This guide documents the local Apache Airflow setup for Day 10 data pipeline orchestration, smoke testing, baseline execution, and corruption/repair flows without Docker.

---

## 1. Prerequisites & Environment Setup

Airflow dependencies are isolated in a dedicated virtual environment (`.venv-airflow`):

```bash
# 1. Create dedicated virtual environment with Python 3.12 (or Python 3.11/3.13)
python3.12 -m venv .venv-airflow

# 2. Activate virtual environment
source .venv-airflow/bin/activate

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install pinned Airflow dependencies
python -m pip install -r requirements-airflow.txt

# 5. Install current project in editable mode
python -m pip install -e .
```

> [!NOTE]
> Do NOT add `apache-airflow` to `pyproject.toml`.

---

## 2. Setting Airflow Environment Variables

Before running any Airflow commands, export `AIRFLOW_HOME` pointing to the project's `airflow` directory:

```bash
export AIRFLOW_HOME="$PWD/airflow"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
```

---

## 3. Starting Airflow Locally (Standalone Mode)

Start Apache Airflow in standalone mode:

```bash
export AIRFLOW_HOME="$PWD/airflow"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
airflow standalone
```

### Accessing Web UI & Password
- **URL**: `http://localhost:8080`
- **Username**: `admin`
- **Password**: Displayed in terminal output and saved at `$AIRFLOW_HOME/standalone_admin_password.txt`.

---

## 4. Required Execution Order & DAG Details

To ensure artifacts exist when required, trigger the DAGs in the following strict order:

```text
1. day10_airflow_smoke_test  ──►  2. day10_baseline_pipeline  ──►  3. day10_corruption_repair_pipeline
```

### A. Smoke Test DAG (`day10_airflow_smoke_test`)
- **File**: `airflow/dags/smoke_test_dag.py`
- **Purpose**: Verifies environment imports, `load_settings()` path resolution, `data/` directory writability, and XCom path passing.

### B. Baseline Pipeline DAG (`day10_baseline_pipeline`)
- **File**: `airflow/dags/day10_baseline_dag.py`
- **Purpose**: Runs ingestion, cleaning, baseline vector indexing, evaluation set preparation, baseline RAG evaluation, data quality, freshness checks, baseline report generation, and run summary.

### C. Corruption & Repair DAG (`day10_corruption_repair_pipeline`)
- **File**: `airflow/dags/day10_corruption_dag.py`
- **Purpose**: Verifies baseline artifacts exist, applies dataset corruption, evaluates impact, repairs from raw records snapshot, evaluates repaired index, and generates final comparison report.

---

## 5. Artifact Locations

The Airflow DAGs produce artifacts in the standard project `data/` directory (`Settings.paths`):

- **Raw Records**: `data/raw/crossref_records.json`
- **Clean Baseline**: `data/clean/papers_clean.csv`, `data/clean/papers_clean.json`
- **Baseline Embeddings**: `data/embeddings/papers_embeddings.json`
- **Evaluation Test Set**: `data/eval/test_set.json`
- **Baseline Metrics**: `data/results/baseline_metrics.json`
- **Data Quality & Freshness Reports**: `data/quality/baseline_quality.json`, `data/quality/freshness_report.json`
- **Baseline Report**: `data/reports/phase1_report.md`
- **Corrupted Clean**: `data/clean/papers_clean_corrupted.json`
- **Repaired Clean**: `data/clean/papers_clean_repaired.json`
- **Corruption Log**: `data/results/corruption_log.json`
- **Comparison Report**: `data/reports/corruption_report.md`

---

## 6. Viewing Task Logs

- **In Web UI**: Click any DAG $\rightarrow$ Click task node $\rightarrow$ Select **Logs**.
- **On Disk**: Task logs are stored under `$AIRFLOW_HOME/logs/dag_id=<dag_id>/run_id=<run_id>/task_id=<task_id>/`.

---

## 7. Local Testing & Verification Commands

```bash
# 1. Check Python syntax across DAGs and source
python -m compileall src script airflow/dags tests

# 2. Run automated test suite
PYTHONPATH=src pytest -q

# 3. List Airflow DAGs
export AIRFLOW_HOME="$PWD/airflow"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
airflow dags list

# 4. Check for DAG import errors
airflow dags list-import-errors

# 5. Execute DAGs locally using Airflow CLI
airflow dags test day10_airflow_smoke_test 2026-08-05
airflow dags test day10_baseline_pipeline 2026-08-05
airflow dags test day10_corruption_repair_pipeline 2026-08-05
```

---

## 8. Resetting Local Airflow Metadata & Troubleshooting

### Resetting Airflow Metadata
If the SQLite database becomes corrupt or out-of-sync:
```bash
export AIRFLOW_HOME="$PWD/airflow"
airflow db reset -y
airflow db migrate
```

### Common Errors & Solutions
1. **`ModuleNotFoundError: No module named 'core'` or `pipelines`**:
   - Ensure the project is installed in editable mode (`pip install -e .`) or `PYTHONPATH=src` is set.
2. **`FileNotFoundError: Missing baseline artifacts`**:
   - Run `day10_baseline_pipeline` DAG first before running `day10_corruption_repair_pipeline`.
3. **`PermissionError: Data directory not writable`**:
   - Ensure `data/` directory permissions allow write access (`chmod -R u+rw data/`).
