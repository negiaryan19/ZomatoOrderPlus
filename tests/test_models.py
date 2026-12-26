"""Tests for OrderDataset, OrderPulseNet, one-batch overfit, calibration, and ModelRegistry."""

from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from orderpulse.core.schemas import OrderFeatures
from orderpulse.data.enrich import build_enriched_tables
from orderpulse.data.loaders import load_raw_orders
from orderpulse.features.pipeline import (
    CATEGORICAL_FEATURE_COLS,
    DENSE_FEATURE_COLS,
    FeaturePipeline,
    build_feature_table,
    time_based_split,
)
from orderpulse.models.calibration import (
    TemperatureScaler,
    calibrate_logits,
    conformal_interval_coverage,
    cost_optimal_threshold,
    ece,
    fit_conformal_quantile,
)
from orderpulse.models.dataset import (
    TEXT_EMBEDDING_DIM,
    OrderDataset,
    encode_texts_minilm,
    order_collate_fn,
    precompute_kitchen_note_embeddings,
)
from orderpulse.models.network import ModelArchConfig, OrderPulseNet
from orderpulse.models.registry import ModelRegistry, OrderPulsePredictor
from orderpulse.models.trainer import (
    Checkpointer,
    EarlyStopping,
    TrainConfig,
    Trainer,
    _evaluate_predictions,
    predict_dataset,
    run_one_batch_overfit_test,
    run_training_pipeline,
)


def _build_mini_features(sample_raw_csv: Path) -> tuple[pd.DataFrame, FeaturePipeline, np.ndarray]:
    cleaned = load_raw_orders(sample_raw_csv)
    enriched = build_enriched_tables(cleaned, seed=42)
    features = build_feature_table(
        enriched.orders,
        enriched.restaurants,
        enriched.prep_logs,
        enriched.rider_pings,
        enriched.support_tickets,
    )
    features["split"] = time_based_split(features)
    pipeline = FeaturePipeline().fit(features.loc[features["split"] == "train"])
    features = pipeline.transform(features)
    rng = np.random.default_rng(42)
    fake_text = rng.normal(0.0, 0.1, size=(len(features), TEXT_EMBEDDING_DIM)).astype(np.float32)
    return features, pipeline, fake_text


def test_order_dataset_network_and_one_batch_overfit(sample_raw_csv: Path) -> None:
    """Verify OrderDataset collation, OrderPulseNet shapes, and one-batch overfit."""
    features, pipeline, text_embs = _build_mini_features(sample_raw_csv)
    train_mask = (features["split"] == "train").to_numpy()
    ds = OrderDataset(
        features.loc[train_mask].reset_index(drop=True), pipeline, text_embs[train_mask]
    )

    batch = order_collate_fn([ds[i] for i in range(16)])
    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    net = OrderPulseNet(arch)
    net.eval()

    delay_pred, breach_logit = net(
        batch["categoricals"],  # type: ignore[arg-type]
        batch["dense"],  # type: ignore[arg-type]
        batch["text_emb"],  # type: ignore[arg-type]
    )
    assert delay_pred.shape == (16,)
    assert breach_logit.shape == (16,)

    # Verify ablation modes run cleanly
    onehot_net = OrderPulseNet(
        ModelArchConfig(vocab_sizes=vocab_sizes, use_text=False, use_entity_embeddings=False)
    )
    onehot_net.eval()
    d2, b2 = onehot_net(batch["categoricals"], batch["dense"], batch["text_emb"])  # type: ignore[arg-type]
    assert d2.shape == (16,) and b2.shape == (16,)

    init_loss, final_loss = run_one_batch_overfit_test(ds, arch, steps=120)
    assert final_loss < init_loss * 0.15


def test_temperature_scaler_ece_and_cost_threshold() -> None:
    """Verify TemperatureScaler improves calibration ECE and finds optimal tau*."""
    rng = np.random.default_rng(42)
    true_probs = rng.uniform(0.05, 0.95, size=2000)
    labels = (rng.random(2000) < true_probs).astype(np.float32)
    # Overconfident logits (too sharp)
    logits = np.log(true_probs / (1.0 - true_probs)) * 3.0

    raw_probs = calibrate_logits(logits, 1.0)
    scaler = TemperatureScaler()
    temp = scaler.fit(logits, labels)
    cal_probs = calibrate_logits(logits, temp)

    assert temp > 1.5
    assert ece(cal_probs, labels) < ece(raw_probs, labels)

    cost_res = cost_optimal_threshold(cal_probs, labels)
    assert 0.05 <= cost_res.optimal_threshold <= 0.95
    assert cost_res.savings_per_1k > 0.0
    assert cost_res.savings_high_c_reactive > cost_res.savings_low_c_reactive


@pytest.mark.asyncio
async def test_trainer_registry_and_predictor(sample_raw_csv: Path, tmp_path: Path) -> None:
    """Verify Trainer loop, ModelRegistry save/promote/load, and async CPU prediction."""
    features, pipeline, text_embs = _build_mini_features(sample_raw_csv)
    tr_mask = (features["split"] == "train").to_numpy()
    va_mask = (features["split"] == "val").to_numpy()

    tr_ds = OrderDataset(features.loc[tr_mask].reset_index(drop=True), pipeline, text_embs[tr_mask])
    va_ds = OrderDataset(features.loc[va_mask].reset_index(drop=True), pipeline, text_embs[va_mask])

    from torch.utils.data import DataLoader

    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, collate_fn=order_collate_fn)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, collate_fn=order_collate_fn)

    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)
    Trainer(model, TrainConfig(epochs=3, batch_size=64)).fit(tr_loader, va_loader)

    registry = ModelRegistry(tmp_path / "models")
    registry.save(
        version="v1",
        model=model,
        arch=arch,
        metrics={"mae": 3.5},
        calibration={"temperature": 1.2, "ece_before": 0.08, "ece_after": 0.03, "tau_star": 0.45},
        pipeline=pipeline,
    )
    registry.promote("v1")
    bundle = registry.load()

    predictor = OrderPulsePredictor(bundle=bundle)
    pred = await predictor.predict(
        OrderFeatures(
            order_id="ZMT-BLR-20260615-000001",
            restaurant_id="UNSEEN-REST",
            zone_id="UNSEEN-ZONE",
            order_placed_at=datetime.now(UTC),
            distance_km=4.8,
            weather="Stormy",
            traffic_density="Jam",
            is_festival=True,
            kitchen_note="biryani delayed",
        )
    )
    assert 0.0 <= pred.sla_breach_probability <= 1.0
    assert pred.risk_band in {"LOW", "MEDIUM", "HIGH"}
    assert len(pred.top_drivers) >= 2
    assert pred.model_version == "orderpulse-net-v1"


def test_trainer_singleton_trailing_batch_and_cache_invalidation(
    sample_raw_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify BatchNorm safety on singleton trailing batches, <2 overfit guard, and SHA cache invalidation."""
    from torch.utils.data import DataLoader

    features, pipeline, fake_text = _build_mini_features(sample_raw_csv)
    # 3 train rows with batch_size=2 leaves a trailing batch of size 1 unless drop_last is enabled
    train_df = features.loc[features["split"] == "train"].iloc[:3].reset_index(drop=True)
    val_df = features.loc[features["split"] == "val"].iloc[:4].reset_index(drop=True)
    train_ds = OrderDataset(train_df, pipeline, fake_text[: len(train_df)])
    val_ds = OrderDataset(val_df, pipeline, fake_text[: len(val_df)])

    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)
    drop_singleton = (len(train_ds) > 2) and (len(train_ds) % 2 == 1)
    assert drop_singleton is True

    tr_loader: DataLoader = DataLoader(
        train_ds, batch_size=2, shuffle=True, drop_last=drop_singleton, collate_fn=order_collate_fn
    )
    va_loader: DataLoader = DataLoader(
        val_ds, batch_size=4, shuffle=False, collate_fn=order_collate_fn
    )
    trainer = Trainer(model, TrainConfig(epochs=1, batch_size=2, patience=1))
    trainer.fit(tr_loader, va_loader)
    assert len(trainer.history) == 1

    # Single-sample dataset must raise clear ValueError instead of failing mid-BatchNorm
    one_ds = OrderDataset(train_df.iloc[:1], pipeline, fake_text[:1])
    with pytest.raises(ValueError, match="at least 2"):
        run_one_batch_overfit_test(one_ds, arch, steps=2)

    # Cache invalidation when kitchen notes change under the same model name and cache path
    calls = {"n": 0}

    def _fake_encode(notes: list[str], model_name: str = "") -> np.ndarray:
        _ = model_name
        calls["n"] += 1
        return np.full((len(notes), TEXT_EMBEDDING_DIM), float(calls["n"]), dtype=np.float32)

    monkeypatch.setattr("orderpulse.models.dataset.encode_texts_minilm", _fake_encode)
    cache_path = tmp_path / "notes.parquet"
    df1 = pd.DataFrame({"order_id": ["O-1"], "kitchen_note": ["biryani delayed"]})
    df2 = pd.DataFrame({"order_id": ["O-1"], "kitchen_note": ["soup spilled"]})
    emb1 = precompute_kitchen_note_embeddings(df1, cache_path=cache_path)
    assert calls["n"] == 1
    emb2 = precompute_kitchen_note_embeddings(df1, cache_path=cache_path)
    assert calls["n"] == 1 and np.allclose(emb1, emb2)
    emb3 = precompute_kitchen_note_embeddings(df2, cache_path=cache_path)
    assert calls["n"] == 2 and not np.allclose(emb1, emb3)

    # TemperatureScaler property must match clamped forward temperature, and ablation has zero trainable per-entity params
    scaler_clamped = TemperatureScaler(initial_temperature=100.0)
    assert scaler_clamped.temperature == pytest.approx(20.0)
    ablation_net = OrderPulseNet(
        ModelArchConfig(vocab_sizes=vocab_sizes, use_entity_embeddings=False)
    )
    assert all(not p.requires_grad for p in ablation_net.onehot_projs.parameters())

    # Trainer & predict_dataset reject empty loaders cleanly instead of reporting 0 val loss
    empty_loader: DataLoader = DataLoader([], batch_size=2)
    with pytest.raises(ValueError, match="Validation DataLoader"):
        trainer.fit(tr_loader, empty_loader)
    with pytest.raises(ValueError, match="empty DataLoader"):
        predict_dataset(model, empty_loader)


def test_conformal_quantile_coverage_and_integrated_gradients(
    sample_raw_csv: Path, tmp_path: Path
) -> None:
    """Verify split conformal 90% coverage helper, conformal intervals, and IG driver strings."""
    rng = np.random.default_rng(7)
    val_preds = rng.uniform(5.0, 25.0, size=200)
    val_targets = val_preds + rng.normal(0.0, 2.5, size=200)
    q_hat = fit_conformal_quantile(val_preds, val_targets, alpha=0.10)
    assert q_hat > 0.0
    test_preds = rng.uniform(5.0, 25.0, size=200)
    test_targets = test_preds + rng.normal(0.0, 2.5, size=200)
    assert conformal_interval_coverage(test_preds, test_targets, q_hat) >= 0.80

    _, pipeline, _ = _build_mini_features(sample_raw_csv)
    pipeline.global_medians.update(
        {
            "kitchen_load_30m": 1.25,
            "zone_density_60m": 4.5,
            "rider_rolling_speed_kmph": 13.25,
            "refund_count_30d": 2.0,
        }
    )
    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)

    registry = ModelRegistry(tmp_path / "models")
    registry.save(
        "v_conf",
        model,
        arch,
        {"mae": 2.9},
        {"temperature": 1.1, "tau_star": 0.45, "conformal_q90": 4.2, "conformal_coverage": 0.90},
        pipeline,
    )
    bundle = registry.load("v_conf")
    predictor = OrderPulsePredictor(bundle=bundle)
    request_features = OrderFeatures(
        order_id="ZMT-BLR-20260615-000777",
        restaurant_id="RST-BLR-0001",
        zone_id="BLR-ZONE-01",
        order_placed_at=datetime.now(UTC),
        distance_km=5.4,
        weather="Stormy",
        traffic_density="Jam",
        is_festival=True,
        kitchen_note="biryani delayed",
    )
    _, dense_raw, _ = predictor._order_to_arrays(request_features)
    for column, expected in {
        "kitchen_load_30m": 1.25,
        "zone_density_60m": 4.5,
        "rider_rolling_speed_kmph": 13.25,
        "refund_count_30d": 2.0,
    }.items():
        assert dense_raw[DENSE_FEATURE_COLS.index(column)] == pytest.approx(expected)
    pred = predictor.predict_sync(request_features)
    assert pred.delay_interval_low is not None and pred.delay_interval_high is not None
    assert pred.delay_interval_coverage == pytest.approx(0.90)
    assert pred.delay_interval_low == pytest.approx(pred.predicted_delay_min - 4.2, abs=0.05)
    assert pred.delay_interval_high == pytest.approx(pred.predicted_delay_min + 4.2, abs=0.05)
    assert len(pred.top_drivers) == 3
    assert all(d.endswith("m)") and ("+" in d or "-" in d) for d in pred.top_drivers)


def test_bias_calibration_ist_timezone_and_numeric_version_sort(
    sample_raw_csv: Path, tmp_path: Path
) -> None:
    """Verify calibration bias shift, UTC-vs-IST inference equivalence, and v10 > v2 version sort."""
    rng = np.random.default_rng(99)
    true_probs = rng.uniform(0.10, 0.90, size=2000)
    labels = (rng.random(2000) < true_probs).astype(np.float32)
    # Systematically offset logits (pos_weight shift) so temperature alone cannot fix calibration
    shifted_logits = np.log(true_probs / (1.0 - true_probs)) * 2.0 + 1.8

    scaler = TemperatureScaler()
    temp = scaler.fit(shifted_logits, labels)
    cal_probs = calibrate_logits(shifted_logits, temp, scaler.bias_value)
    no_bias_probs = calibrate_logits(shifted_logits, temp, 0.0)
    assert abs(scaler.bias_value) > 0.5
    assert ece(cal_probs, labels) < ece(no_bias_probs, labels) * 0.5

    _, pipeline, _ = _build_mini_features(sample_raw_csv)
    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)

    reg = ModelRegistry(tmp_path / "models")
    reg.save("v2", model, arch, {"mae": 3.0}, {"temperature": 1.1, "tau_star": 0.5}, pipeline)
    reg.save(
        "v10",
        model,
        arch,
        {"mae": 2.4},
        {"temperature": 1.4, "bias": -1.2, "tau_star": 0.45},
        pipeline,
    )
    (tmp_path / "models" / ".v99.staging_abc").mkdir(parents=True, exist_ok=True)
    assert reg.get_promoted_version() == "v10"

    bundle = reg.load()
    assert bundle.calibration_bias == pytest.approx(-1.2)

    predictor = OrderPulsePredictor(bundle=bundle)
    utc_dt = datetime(2026, 6, 15, 14, 0, tzinfo=UTC)
    ist_dt = utc_dt.astimezone(ZoneInfo("Asia/Kolkata"))
    pred_utc = predictor.predict_sync(
        OrderFeatures(
            order_id="ZMT-BLR-20260615-000888",
            restaurant_id="RST-BLR-0001",
            zone_id="BLR-ZONE-01",
            order_placed_at=utc_dt,
            distance_km=4.2,
            weather="Sunny",
            traffic_density="Medium",
        )
    )
    pred_ist = predictor.predict_sync(
        OrderFeatures(
            order_id="ZMT-BLR-20260615-000888",
            restaurant_id="RST-BLR-0001",
            zone_id="BLR-ZONE-01",
            order_placed_at=ist_dt,
            distance_km=4.2,
            weather="Sunny",
            traffic_density="Medium",
        )
    )
    assert pred_utc.predicted_delay_min == pytest.approx(pred_ist.predicted_delay_min, abs=1e-4)
    assert pred_utc.sla_breach_probability == pytest.approx(
        pred_ist.sla_breach_probability, abs=1e-4
    )


def test_trainer_helpers_and_full_training_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover EarlyStopping, Checkpointer, _evaluate_predictions, SummaryWriter, and run_training_pipeline."""
    from orderpulse.config import Settings
    from orderpulse.data.dev_seed import generate_dev_orders_csv
    from orderpulse.features.pipeline import run_data_pipeline

    # EarlyStopping and Checkpointer state transitions
    es = EarlyStopping(patience=2, min_delta=1e-3)
    assert es.step(1.0) is False and es.counter == 0
    assert es.step(1.0) is False and es.counter == 1
    assert es.step(0.95) is False and es.counter == 0
    assert es.step(0.96) is False and es.counter == 1
    assert es.step(0.97) is True and es.should_stop is True

    mini_model = OrderPulseNet(
        ModelArchConfig(vocab_sizes={c: 2 for c in CATEGORICAL_FEATURE_COLS})
    )
    cp = Checkpointer()
    assert cp.update(0.8, mini_model) is True
    assert cp.update(0.9, mini_model) is False

    # _evaluate_predictions when stormy_fest_mask is all False
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 1.5, size=60).astype(np.float32)
    y_cls = (rng.random(60) < 0.3).astype(np.float32)
    delay_t = rng.uniform(0.0, 15.0, size=60).astype(np.float32)
    delay_p = delay_t + rng.normal(0.0, 1.5, size=60).astype(np.float32)
    eval_res = _evaluate_predictions(
        val_logits=logits,
        val_y_cls=y_cls,
        test_delay_pred=delay_p,
        test_logits=logits,
        test_y_reg=delay_t,
        test_y_cls=y_cls,
        stormy_fest_mask=np.zeros(60, dtype=bool),
    )
    assert eval_res.stormy_festival_mae == pytest.approx(eval_res.mae)

    # Full run_training_pipeline with offline deterministic note encoder and 1-epoch sweeps
    raw_csv = generate_dev_orders_csv(tmp_path / "orders_base.csv", n_rows=320, seed=19)
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    cfg = Settings(
        project_root=tmp_path,
        raw_orders_path=raw_csv,
        processed_dir=processed_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        random_seed=19,
        model_version="v3",
    )
    run_data_pipeline(cfg)

    def _stub_encode(notes: list[str], model_name: str = "") -> np.ndarray:
        _ = model_name
        vecs = np.full(
            (len(notes), TEXT_EMBEDDING_DIM), 1.0 / np.sqrt(TEXT_EMBEDDING_DIM), dtype=np.float32
        )
        return vecs

    monkeypatch.setattr("orderpulse.models.dataset.encode_texts_minilm", _stub_encode)
    orig_train_cfg = TrainConfig
    monkeypatch.setattr(
        "orderpulse.models.trainer.TrainConfig",
        lambda **kw: orig_train_cfg(**{**kw, "epochs": 1}),
    )

    promoted = run_training_pipeline(cfg)
    assert float(str(promoted["mae"])) >= 0.0
    assert (reports_dir / "week2_experiments.csv").exists()
    assert (reports_dir / "week2_history.json").exists()
    assert (models_dir / "v3" / "calibration.json").exists()
    assert (models_dir / "promoted.json").exists()
    assert (tmp_path / "runs" / "v3").exists()
    loaded_bundle = ModelRegistry(models_dir).load()
    assert loaded_bundle.version == "v3"


def test_encode_texts_minilm_empty_and_dedup_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover encode_texts_minilm empty input short-circuit, local-cache fallback, and dedup."""
    assert encode_texts_minilm([]).shape == (0, TEXT_EMBEDDING_DIM)

    encoded_calls: list[list[str]] = []
    init_kwargs: list[dict[str, object]] = []

    class _MockMiniLM:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            init_kwargs.append({"model_name": model_name, **kwargs})
            if kwargs.get("local_files_only"):
                raise OSError("not cached locally")

        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            _ = kwargs
            encoded_calls.append(list(texts))
            out = np.zeros((len(texts), TEXT_EMBEDDING_DIM), dtype=np.float32)
            for idx in range(len(texts)):
                out[idx, idx] = 1.0
            return out

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", _MockMiniLM)
    mats = encode_texts_minilm(["delayed prep", "fresh order", "delayed prep"])
    assert len(init_kwargs) == 2
    assert init_kwargs[0].get("local_files_only") is True
    assert "local_files_only" not in init_kwargs[1]
    assert mats.shape == (3, TEXT_EMBEDDING_DIM)
    assert encoded_calls == [["delayed prep", "fresh order"]]
    assert np.allclose(mats[0], mats[2])
    assert not np.allclose(mats[0], mats[1])


def test_calibration_edge_cases_and_strong_wolfe() -> None:
    """Verify TemperatureScaler validation, degenerate convergence, and conformal error guards."""
    scaler = TemperatureScaler()
    with pytest.raises(ValueError, match="non-empty"):
        scaler.fit(np.array([], dtype=np.float32), np.array([], dtype=np.float32))
    with pytest.raises(ValueError, match="equal length"):
        scaler.fit(np.array([0.1, 0.2], dtype=np.float32), np.array([1.0], dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        scaler.fit(
            np.array([0.1, np.nan], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32)
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        scaler.fit(np.array([0.1, 0.2], dtype=np.float32), np.array([1.0, 2.0], dtype=np.float32))

    # Degenerate constant logits + separable logits still converge with finite T, b
    deg_scaler = TemperatureScaler()
    deg_t = deg_scaler.fit(
        np.zeros(20, dtype=np.float32),
        np.ones(20, dtype=np.float32),
    )
    assert 0.05 <= deg_t <= 20.0
    assert np.isfinite(deg_scaler.bias_value) and deg_scaler.bias_value > 0.0

    sep_scaler = TemperatureScaler()
    sep_t = sep_scaler.fit(
        np.array([-8.0] * 10 + [8.0] * 10, dtype=np.float32),
        np.array([0.0] * 10 + [1.0] * 10, dtype=np.float32),
    )
    assert 0.05 <= sep_t <= 20.0 and np.isfinite(sep_scaler.bias_value)

    with pytest.raises(ValueError, match="alpha"):
        fit_conformal_quantile(np.array([1.0]), np.array([1.0]), alpha=1.0)
    with pytest.raises(ValueError, match="equal length"):
        fit_conformal_quantile(np.array([1.0, 2.0]), np.array([1.0]), alpha=0.1)
    assert conformal_interval_coverage(np.array([]), np.array([]), 1.0) == 0.0
    assert ece(np.array([], dtype=np.float32), np.array([], dtype=np.float32)) == 0.0
    assert calibrate_logits(np.array([0.0], dtype=np.float32), temperature=1000.0).shape == (1,)


def test_model_registry_lifecycle_and_predictor_live_cache(
    sample_raw_csv: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover registry overwrite/rollback/errors, custom version sort, live LRU note cache, and precomputed emb."""
    from orderpulse.models.registry import _version_sort_key

    assert _version_sort_key("custom_tag")[0] == 0
    assert _version_sort_key("v2") < _version_sort_key("v10")

    empty_reg = ModelRegistry(tmp_path / "empty_models")
    with pytest.raises(FileNotFoundError, match="No model versions"):
        empty_reg.get_promoted_version()
    with pytest.raises(FileNotFoundError, match="missing model version"):
        empty_reg.promote("v99")

    _, pipeline, _ = _build_mini_features(sample_raw_csv)
    vocab_sizes = {c: len(pipeline.cat_vocabs[c]) for c in CATEGORICAL_FEATURE_COLS}
    arch = ModelArchConfig(vocab_sizes=vocab_sizes)
    model = OrderPulseNet(arch)

    reg = ModelRegistry(tmp_path / "models_lc")
    reg.save("v1", model, arch, {"mae": 4.0}, {"temperature": 1.0, "tau_star": 0.5}, pipeline)
    # Overwrite existing version cleanly (exercises backup + cleanup path)
    reg.save("v1", model, arch, {"mae": 3.0}, {"temperature": 1.1, "tau_star": 0.45}, pipeline)
    assert reg.load("v1").metrics["mae"] == 3.0
    reg.promote("v1")
    assert reg.get_promoted_version() == "v1"

    # Rollback restores previous version if directory swap fails
    orig_replace = Path.replace

    def _fail_second_swap(self: Path, target: Path) -> Path:
        if ".staging_" in self.name and target.name == "v1":
            raise OSError("simulated swap failure")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _fail_second_swap)
    with pytest.raises(OSError, match="simulated swap failure"):
        reg.save("v1", model, arch, {"mae": 1.0}, {"temperature": 1.0, "tau_star": 0.5}, pipeline)
    monkeypatch.setattr(Path, "replace", orig_replace)
    assert reg.load("v1").metrics["mae"] == 3.0

    # Verify live LRU note cache hit, eviction, cache lookup hit, and precomputed embedding path
    encode_calls: list[str] = []

    class _FakeEncoder:
        def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
            _ = kwargs
            encode_calls.append(texts[0])
            vec = np.zeros((1, TEXT_EMBEDDING_DIM), dtype=np.float32)
            vec[0, len(encode_calls) % TEXT_EMBEDDING_DIM] = 1.0
            return vec

    static_vec = np.full((TEXT_EMBEDDING_DIM,), 0.01, dtype=np.float32)
    predictor = OrderPulsePredictor(
        bundle=reg.load("v1"),
        note_embedding_lookup={"known note": static_vec},
        text_encoder=_FakeEncoder(),
    )
    predictor._max_live_cache_entries = 2
    assert np.allclose(predictor._encode_note_fast("known note"), static_vec.reshape(1, -1))
    e1 = predictor._encode_note_fast("unseen one")
    e2 = predictor._encode_note_fast("unseen one")
    assert np.allclose(e1, e2) and encode_calls == ["unseen one"]
    predictor._encode_note_fast("unseen two")
    predictor._encode_note_fast("unseen three")
    assert "unseen one" not in predictor._live_note_cache
    assert len(predictor._live_note_cache) == 2

    # Precomputed kitchen_note_embedding bypasses encoder completely
    pre_emb = [0.02] * TEXT_EMBEDDING_DIM
    pred = predictor.predict_sync(
        OrderFeatures(
            order_id="ZMT-BLR-20260615-000999",
            restaurant_id="RST-BLR-0001",
            zone_id="BLR-ZONE-01",
            order_placed_at=datetime.now(UTC),
            distance_km=3.5,
            weather="Sunny",
            traffic_density="Low",
            kitchen_note="never encoded",
            kitchen_note_embedding=pre_emb,
        )
    )
    assert pred.order_id == "ZMT-BLR-20260615-000999"
    assert "never encoded" not in encode_calls
