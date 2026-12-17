"""Tests for the unified OrderPulse CLI dispatcher."""

from pathlib import Path
from unittest.mock import patch

from orderpulse.cli import build_parser, main
from orderpulse.config import Settings


def test_cli_dev_data_and_dispatch(tmp_path: Path) -> None:
    """Verify parser subcommands and dispatch across all CLI modes."""
    parser = build_parser()
    parsed = parser.parse_args(["eval", "--suite", "rag"])
    assert parsed.command == "eval" and parsed.suite == "rag"

    raw_csv = tmp_path / "orders_base.csv"
    cfg = Settings(project_root=tmp_path, raw_orders_path=raw_csv, random_seed=5)
    assert main(["dev-data", "--rows", "320", "--force"], settings=cfg) == 0
    assert raw_csv.exists()

    with patch("orderpulse.features.pipeline.run_data_pipeline") as mock_data:
        assert main(["data"], settings=cfg) == 0
        mock_data.assert_called_once_with(cfg)

    with patch("orderpulse.models.trainer.run_training_pipeline") as mock_train:
        assert main(["train", "--model-version", "v4"], settings=cfg) == 0
        assert mock_train.call_args.args[0].model_version == "v4"

    with patch("orderpulse.rag.index.main") as mock_index:
        assert main(["index"], settings=cfg) == 0
        mock_index.assert_called_once_with(cfg)

    with (
        patch("orderpulse.evaluation.model_eval.run_model_evaluation") as mock_me,
        patch("orderpulse.evaluation.rag_eval.run_rag_evaluation") as mock_re,
        patch("orderpulse.evaluation.agent_eval.run_agent_evaluation") as mock_ae,
    ):
        assert main(["eval", "--suite", "all"], settings=cfg) == 0
        mock_me.assert_called_once_with(cfg)
        mock_re.assert_called_once_with(cfg)
        mock_ae.assert_called_once_with(cfg)

    with patch("uvicorn.run") as mock_uvicorn:
        assert main(["serve", "--host", "0.0.0.0", "--port", "9000"], settings=cfg) == 0
        mock_uvicorn.assert_called_once_with(
            "orderpulse.api.main:app",
            host="0.0.0.0",
            port=9000,
            log_level=cfg.log_level.lower(),
        )

    load_calls: list[dict[str, object]] = []

    async def _fake_load(**kwargs: object) -> dict[str, object]:
        load_calls.append(kwargs)
        return {"ok": True}

    with patch("orderpulse.evaluation.load_test.run_load_test", side_effect=_fake_load):
        assert (
            main(
                [
                    "load-test",
                    "--risk-requests",
                    "10",
                    "--agent-requests",
                    "5",
                    "--concurrency",
                    "8",
                ],
                settings=cfg,
            )
            == 0
        )
    assert len(load_calls) == 1
    assert load_calls[0] == {
        "base_url": "http://127.0.0.1:8000",
        "n_risk_requests": 10,
        "n_agent_requests": 5,
        "concurrency": 8,
        "settings": cfg,
    }
