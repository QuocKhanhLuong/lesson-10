from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from airflow.decorators import dag, task


@dag(
    dag_id="day10_airflow_smoke_test",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["smoke_test", "day10"],
)
def day10_airflow_smoke_test_dag():
    @task
    def inspect_environment() -> dict[str, Any]:
        """Inspect environment, verify core.config import, settings resolution, and data directory writability."""
        from core.config import load_settings

        settings = load_settings()
        project_dir = settings.paths.project_dir

        data_dir = project_dir / "data"
        airflow_data_dir = data_dir / "airflow"
        airflow_data_dir.mkdir(parents=True, exist_ok=True)

        test_file = airflow_data_dir / ".write_test"
        try:
            test_file.write_text("write_test", encoding="utf-8")
            test_file.unlink()
        except Exception as exc:
            raise RuntimeError(f"Data directory '{airflow_data_dir}' is not writable: {exc}") from exc

        return {
            "project_dir": str(project_dir),
            "data_dir": str(data_dir),
            "airflow_data_dir": str(airflow_data_dir),
            "status": "environment_ok",
        }

    @task
    def write_smoke_artifact(env_info: dict[str, Any]) -> dict[str, Any]:
        """Write data/airflow/smoke_test.json and return artifact metadata via XCom."""
        from core.config import load_settings

        settings = load_settings()
        airflow_data_dir = settings.paths.project_dir / "data" / "airflow"
        airflow_data_dir.mkdir(parents=True, exist_ok=True)

        artifact_path = airflow_data_dir / "smoke_test.json"
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "smoke_test_passed",
            "project_dir": env_info.get("project_dir"),
            "test_key": "day10_airflow_smoke_test",
        }

        with open(artifact_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return {
            "artifact_path": str(artifact_path),
            "status": "written",
            "timestamp": payload["timestamp"],
        }

    @task
    def read_smoke_artifact(write_info: dict[str, Any]) -> dict[str, Any]:
        """Read and validate data/airflow/smoke_test.json artifact path received from XCom."""
        artifact_path_str = write_info.get("artifact_path")
        if not artifact_path_str:
            raise ValueError("XCom payload missing 'artifact_path'")

        artifact_path = Path(artifact_path_str)
        if not artifact_path.exists():
            raise FileNotFoundError(f"Smoke test artifact file missing at: {artifact_path}")

        with open(artifact_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if payload.get("status") != "smoke_test_passed":
            raise ValueError(f"Invalid artifact payload status: {payload.get('status')}")

        if payload.get("test_key") != "day10_airflow_smoke_test":
            raise ValueError(f"Invalid artifact payload test_key: {payload.get('test_key')}")

        return {
            "artifact_path": str(artifact_path),
            "validated": True,
            "status": payload["status"],
        }

    env_info = inspect_environment()
    write_info = write_smoke_artifact(env_info)
    read_smoke_artifact(write_info)


dag_obj = day10_airflow_smoke_test_dag()
