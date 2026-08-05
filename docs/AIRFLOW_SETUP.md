# Apache Airflow Local Setup Guide

This guide documents the local Apache Airflow setup for Day 10 data pipeline orchestration and smoke testing without Docker.

---

## 1. Prerequisites & Virtual Environment Setup

To keep Airflow dependencies isolated from the main project environment, use a dedicated virtual environment (`.venv-airflow`):

```bash
# 1. Create a dedicated virtual environment with Python 3.12 (or Python 3.11/3.13)
python3.12 -m venv .venv-airflow

# 2. Activate the virtual environment
source .venv-airflow/bin/activate

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install pinned Airflow dependencies
python -m pip install -r requirements-airflow.txt

# 5. Install the project in editable mode into the Airflow environment
python -m pip install -e .
```

> [!NOTE]
> Do NOT add `apache-airflow` to `pyproject.toml`. Airflow dependencies remain strictly inside `requirements-airflow.txt`.

---

## 2. Environment Configuration

Always set `AIRFLOW_HOME` to the project's `airflow` directory prior to running Airflow commands:

```bash
export AIRFLOW_HOME="$PWD/airflow"
```

---

## 3. Local Airflow Startup (Standalone Mode)

Start Apache Airflow in standalone mode (runs scheduler, webserver, and triggerer in one process):

```bash
export AIRFLOW_HOME="$PWD/airflow"
airflow standalone
```

### Accessing the Web UI & Password
- **Web UI URL**: `http://localhost:8080`
- **Username**: `admin`
- **Password**: Found in `$AIRFLOW_HOME/standalone_admin_password.txt` (or displayed in the terminal output when running `airflow standalone`).

---

## 4. Smoke Test DAG Details

The smoke test DAG is located at `airflow/dags/smoke_test_dag.py`.

### DAG Metadata
- **`dag_id`**: `day10_airflow_smoke_test`
- **`schedule`**: `None`
- **`catchup`**: `False`
- **`max_active_runs`**: `1`

### Task Pipeline Flow
```text
inspect_environment ──► write_smoke_artifact ──► read_smoke_artifact
```

1. **`inspect_environment`**: Imports `core.config`, resolves `load_settings()`, verifies repository path resolution, and confirms `data/` directory writability.
2. **`write_smoke_artifact`**: Writes `data/airflow/smoke_test.json` with timestamp and metadata, and passes the artifact path via XCom.
3. **`read_smoke_artifact`**: Reads and validates `data/airflow/smoke_test.json` using the artifact path received from XCom.

---

## 5. Verification & Testing Commands

### A. Syntax & Import Check
```bash
export AIRFLOW_HOME="$PWD/airflow"
python -m compileall airflow/dags src
```

### B. List Discovered DAGs
```bash
export AIRFLOW_HOME="$PWD/airflow"
airflow dags list
```

### C. Check for Import Errors
```bash
export AIRFLOW_HOME="$PWD/airflow"
airflow dags list-import-errors
```

### D. Execute Smoke Test DAG locally
```bash
export AIRFLOW_HOME="$PWD/airflow"
airflow dags test day10_airflow_smoke_test 2026-08-05
```

---

## 6. Stopping Airflow

To stop Airflow standalone mode:
Press `Ctrl + C` in the terminal running `airflow standalone`.
