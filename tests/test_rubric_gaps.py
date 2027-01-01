"""Regression checks for development isolation and honest review/evaluation accounting."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orderpulse.config import Settings
from orderpulse.evaluation import phase2_eval
from orderpulse.evaluation.ops_snapshot import load_phase2_eval_state
from orderpulse.evaluation.rubric_ml import load_development_features, select_threshold


def test_dev_eval_never_reads_heldout_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "eval_sets"
    data.mkdir()
    (data / "phase2_dev_cases.jsonl").write_text('{"category":"dev"}\n')
    # These invalid files would raise if the development runner read or hashed them.
    (data / "phase2_eval_cases.jsonl").write_bytes(b"\xff")
    (data / "phase2_adversarial.jsonl").write_bytes(b"\xff")

    def unavailable(*args: object, **kwargs: object) -> None:
        assert kwargs["allow_fallback"] is False
        raise phase2_eval.ProviderUnavailableError("test provider unavailable")

    monkeypatch.setattr(phase2_eval, "build_llm_client", unavailable)
    record = phase2_eval.run_phase2_evaluation(
        provider="ollama", settings=Settings(project_root=tmp_path), split="dev"
    )
    assert record["status"] == "NOT_RUN"
    assert record["evaluation_split"] == "dev"
    assert str(record["eval_dataset_version"]).startswith("phase2-dev:")
    with pytest.raises(ValueError, match="human-review template"):
        phase2_eval.run_phase2_evaluation(
            provider="offline",
            settings=Settings(project_root=tmp_path),
            split="dev",
            export_review_csv=True,
        )


def test_training_reader_excludes_test_week(tmp_path: Path) -> None:
    path = tmp_path / "features.parquet"
    pd.DataFrame(
        {
            "split": ["train", "val", "test"],
            "order_placed_at": pd.to_datetime(["2022-03-01", "2022-03-26", "2022-04-01"], utc=True),
            "sla_breach": [0, 1, 999],
        }
    ).to_parquet(path)
    df = load_development_features(path)
    assert len(df) == 2
    assert 999 not in df["sla_breach"].tolist()
    df.loc[0, "order_placed_at"] = pd.Timestamp("2022-04-01", tz="UTC")
    df.to_parquet(path)
    with pytest.raises(ValueError, match="test week"):
        load_development_features(path)


def test_threshold_search_includes_rare_event_probabilities() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.001, 0.002, 0.01, 0.02])
    threshold = select_threshold(y, p)
    assert threshold == pytest.approx(0.01)
    assert np.array_equal(p >= threshold, y.astype(bool))


def test_development_runs_do_not_replace_dashboard_benchmark(tmp_path: Path) -> None:
    runs = tmp_path / "phase2_runs"
    runs.mkdir()
    (runs / "index.json").write_text(
        json.dumps(
            [
                {"run_id": "new-dev", "evaluation_split": "dev", "timestamp_utc": "2027-01-02"},
                {"run_id": "legacy-eval", "timestamp_utc": "2027-01-01"},
            ]
        )
    )
    state = load_phase2_eval_state(tmp_path)
    assert [row["run_id"] for row in state["index"]] == ["legacy-eval"]
