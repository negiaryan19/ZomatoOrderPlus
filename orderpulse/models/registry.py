"""Versioned model registry and async CPU inference predictor."""

import asyncio
import json
import pickle
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
import torch
from numpy.typing import NDArray

from orderpulse.core.logging import get_logger
from orderpulse.core.schemas import OrderFeatures, RiskPrediction
from orderpulse.features.pipeline import (
    CATEGORICAL_FEATURE_COLS,
    DENSE_FEATURE_COLS,
    FeaturePipeline,
)
from orderpulse.models.calibration import calibrate_logits
from orderpulse.models.dataset import TEXT_EMBEDDING_DIM
from orderpulse.models.network import ModelArchConfig, OrderPulseNet

_logger = get_logger("orderpulse.models.registry")
_IST_TZ = ZoneInfo("Asia/Kolkata")


def _version_sort_key(ver_name: str) -> tuple[int, int, str]:
    """Order numeric version tags naturally (``v2`` < ``v10``) ahead of custom tags."""
    match = re.fullmatch(r"v(\d+)", ver_name)
    if match:
        return (1, int(match.group(1)), ver_name)
    return (0, 0, ver_name)


@dataclass(frozen=True)
class LoadedModelBundle:
    """In-memory artifact bundle loaded from a promoted model registry version."""

    version: str
    model: OrderPulseNet
    arch: ModelArchConfig
    pipeline: FeaturePipeline
    temperature: float
    optimal_threshold: float
    metrics: dict[str, object]
    conformal_q90: float | None = None
    conformal_coverage: float = 0.90
    calibration_bias: float = 0.0


class ModelRegistry:
    """Filesystem model registry storing versioned weights, configs, metrics, and scalers."""

    def __init__(self, models_dir: Path) -> None:
        """Initialize registry rooted at ``models_dir``.

        Args:
            models_dir: Directory containing ``v1/``, ``v2/``, etc.
        """
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        version: str,
        model: OrderPulseNet,
        arch: ModelArchConfig,
        metrics: dict[str, object],
        calibration: dict[str, float],
        pipeline: FeaturePipeline,
    ) -> Path:
        """Persist a trained model bundle to ``artifacts/models/{version}/``.

        Args:
            version: Version tag (e.g., ``v1``).
            model: Trained ``OrderPulseNet`` instance.
            arch: Architecture config dataclass.
            metrics: Evaluation metrics dictionary.
            calibration: Calibration dictionary (``temperature``, ``ece_before``, ``ece_after``, ``tau_star``).
            pipeline: Fitted ``FeaturePipeline``.

        Returns:
            Path to the created version directory.
        """
        ver_dir = self.models_dir / version
        gen_id = uuid.uuid4().hex[:8]
        staging_dir = self.models_dir / f".{version}.staging_{gen_id}"
        backup_dir: Path | None = None
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            torch.save(model.state_dict(), staging_dir / "model.pt")
            (staging_dir / "config.json").write_text(
                json.dumps(asdict(arch), indent=2), encoding="utf-8"
            )
            (staging_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            (staging_dir / "calibration.json").write_text(
                json.dumps(calibration, indent=2), encoding="utf-8"
            )
            with (staging_dir / "encoders.pkl").open("wb") as fh:
                pickle.dump(pipeline, fh)

            if ver_dir.exists():
                backup_dir = self.models_dir / f".{version}.backup_{gen_id}"
                ver_dir.replace(backup_dir)
            try:
                staging_dir.replace(ver_dir)
            except Exception:
                if backup_dir is not None and backup_dir.exists() and not ver_dir.exists():
                    backup_dir.replace(ver_dir)
                raise
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        _logger.info("saved_model_version", version=version, path=str(ver_dir))
        return ver_dir

    def promote(self, version: str) -> Path:
        """Mark ``version`` as the active promoted model for serving.

        Args:
            version: Version tag already saved in ``models_dir``.

        Returns:
            Path to ``promoted.json``.
        """
        ver_dir = self.models_dir / version
        if not ver_dir.exists():
            raise FileNotFoundError(f"Cannot promote missing model version: {ver_dir}")
        promoted_path = self.models_dir / "promoted.json"
        tmp_path = self.models_dir / f".promoted.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp_path.write_text(json.dumps({"version": version}, indent=2), encoding="utf-8")
            tmp_path.replace(promoted_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        _logger.info("promoted_model_version", version=version)
        return promoted_path

    def get_promoted_version(self) -> str:
        """Return currently promoted version string, defaulting to latest saved version."""
        promoted_path = self.models_dir / "promoted.json"
        if promoted_path.exists():
            data = json.loads(promoted_path.read_text(encoding="utf-8"))
            return str(data["version"])
        versions = sorted(
            (
                p.name
                for p in self.models_dir.iterdir()
                if p.is_dir() and not p.name.startswith(".")
            ),
            key=_version_sort_key,
        )
        if not versions:
            raise FileNotFoundError(f"No model versions found in {self.models_dir}")
        return versions[-1]

    def load(self, version: str | None = None) -> LoadedModelBundle:
        """Load weights, architecture, calibration, metrics, and encoders from disk.

        Args:
            version: Specific version tag or ``None`` to load the promoted version.

        Returns:
            Ready-to-serve ``LoadedModelBundle``.
        """
        ver = version or self.get_promoted_version()
        ver_dir = self.models_dir / ver
        config_raw = json.loads((ver_dir / "config.json").read_text(encoding="utf-8"))
        arch = ModelArchConfig(**config_raw)
        metrics: dict[str, object] = json.loads(
            (ver_dir / "metrics.json").read_text(encoding="utf-8")
        )
        calibration: dict[str, float] = json.loads(
            (ver_dir / "calibration.json").read_text(encoding="utf-8")
        )
        with (ver_dir / "encoders.pkl").open("rb") as fh:
            pipeline: FeaturePipeline = pickle.load(fh)

        model = OrderPulseNet(arch)
        state_dict = torch.load(ver_dir / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        q90_raw = calibration.get("conformal_q90")
        return LoadedModelBundle(
            version=ver,
            model=model,
            arch=arch,
            pipeline=pipeline,
            temperature=float(calibration.get("temperature", 1.0)),
            optimal_threshold=float(calibration.get("tau_star", 0.5)),
            metrics=metrics,
            conformal_q90=None if q90_raw is None else float(q90_raw),
            conformal_coverage=float(calibration.get("conformal_coverage", 0.90)),
            calibration_bias=float(calibration.get("bias", 0.0)),
        )


class OrderPulsePredictor:
    """Async ``Predictor`` implementation wrapping ``LoadedModelBundle`` for CPU batch=1 scoring."""

    def __init__(
        self,
        bundle: LoadedModelBundle,
        note_embedding_lookup: dict[str, NDArray[np.float32]] | None = None,
        text_encoder: object | None = None,
    ) -> None:
        """Initialize predictor with loaded bundle and optional text cache/encoder.

        Args:
            bundle: Loaded ``OrderPulseNet`` artifact bundle.
            note_embedding_lookup: Optional pre-cached note-to-embedding dictionary for low latency.
            text_encoder: Optional ``SentenceTransformer`` instance for unseen notes.
        """
        self.bundle = bundle
        self._note_cache: dict[str, NDArray[np.float32]] = (
            dict(note_embedding_lookup) if note_embedding_lookup else {}
        )
        self._live_note_cache: OrderedDict[str, NDArray[np.float32]] = OrderedDict()
        self._live_cache_lock = threading.Lock()
        self._max_live_cache_entries = 512
        self._text_encoder = text_encoder
        scaler = bundle.pipeline.scaler
        self._scaler_mean = np.asarray(scaler.mean_, dtype=np.float32)
        self._scaler_scale = np.where(
            np.asarray(scaler.scale_, dtype=np.float32) > 0.0,
            np.asarray(scaler.scale_, dtype=np.float32),
            np.float32(1.0),
        )

    def _integrated_gradients_dense(
        self,
        cat_tensors: dict[str, torch.Tensor],
        dense_np: NDArray[np.float32],
        text_np: NDArray[np.float32],
        steps: int = 8,
    ) -> NDArray[np.float32]:
        """Compute signed 8-step Integrated Gradients wrt standardized dense features."""
        alphas = torch.linspace(1.0 / steps, 1.0, steps, dtype=torch.float32).unsqueeze(1)
        base_dense = torch.from_numpy(dense_np)
        interp_dense = (alphas * base_dense).detach().requires_grad_(True)
        cat_batch = {col: t.expand(steps) for col, t in cat_tensors.items()}
        text_batch = torch.from_numpy(text_np).expand(steps, -1)

        with torch.enable_grad():
            delay_preds, _ = self.bundle.model(cat_batch, interp_dense, text_batch)
            grads = torch.autograd.grad(delay_preds.sum(), interp_dense)[0]
        avg_grads = grads.mean(dim=0)
        ig_signed = (base_dense.squeeze(0) * avg_grads).detach().numpy().astype(np.float32)
        return ig_signed

    def _encode_note_fast(self, note: str) -> NDArray[np.float32]:
        """Return L2-normalised 384-d note embedding from cache or fast encoder."""
        clean = note.strip()
        if not clean:
            return np.zeros((1, TEXT_EMBEDDING_DIM), dtype=np.float32)
        cached = self._note_cache.get(clean)
        if cached is not None:
            return cached.reshape(1, TEXT_EMBEDDING_DIM)
        with self._live_cache_lock:
            live_cached = self._live_note_cache.get(clean)
            if live_cached is not None:
                self._live_note_cache.move_to_end(clean)
                return live_cached.reshape(1, TEXT_EMBEDDING_DIM)
        if self._text_encoder is not None and hasattr(self._text_encoder, "encode"):
            emb = self._text_encoder.encode(
                [clean],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            with self._live_cache_lock:
                self._live_note_cache[clean] = emb[0]
                self._live_note_cache.move_to_end(clean)
                if len(self._live_note_cache) > self._max_live_cache_entries:
                    self._live_note_cache.popitem(last=False)
            return cast(NDArray[np.float32], emb.reshape(1, TEXT_EMBEDDING_DIM))
        return np.zeros((1, TEXT_EMBEDDING_DIM), dtype=np.float32)

    def _order_to_arrays(
        self, order: OrderFeatures
    ) -> tuple[dict[str, torch.Tensor], NDArray[np.float32], NDArray[np.float32]]:
        """Convert typed ``OrderFeatures`` directly into categorical tensors and scaled dense NumPy arrays."""
        if order.dense_features is not None and len(order.dense_features) == len(
            DENSE_FEATURE_COLS
        ):
            dense_raw = np.asarray(order.dense_features, dtype=np.float32)
        else:
            raw_ts = order.order_placed_at
            ts = (
                raw_ts.astimezone(_IST_TZ)
                if raw_ts.tzinfo is not None
                else raw_ts.replace(tzinfo=_IST_TZ)
            )
            hour = ts.hour + ts.minute / 60.0
            dow = ts.weekday()
            traffic_ord = {"Low": 0.0, "Medium": 1.0, "High": 2.0, "Jam": 3.0}.get(
                order.traffic_density, 1.0
            )
            city_base = {"Metropolitan": 10.0, "Urban": 12.0, "Semi-Urban": 16.0}.get(
                order.city_type, 12.0
            )
            promised_eta = float(np.clip(round(8.0 + 2.6 * order.distance_km + city_base), 20, 55))
            is_storm_fog = 1.0 if order.weather in {"Stormy", "Fog"} else 0.0
            dense_values = {
                col: float(self.bundle.pipeline.global_medians.get(col, 0.0))
                for col in DENSE_FEATURE_COLS
            }
            dense_values.update(
                {
                    "distance_km": order.distance_km,
                    "promised_eta_min": promised_eta,
                    "order_value_inr": order.order_value_inr,
                    "multiple_deliveries": float(order.multiple_deliveries),
                    "is_festival_int": 1.0 if order.is_festival else 0.0,
                    "hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
                    "hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
                    "day_of_week_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
                    "day_of_week_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
                    "is_weekend": 1.0 if dow >= 5 else 0.0,
                    "is_breakfast": 1.0 if 7.0 <= hour < 11.0 else 0.0,
                    "is_lunch": 1.0 if 11.5 <= hour < 15.5 else 0.0,
                    "is_evening_snack": 1.0 if 16.0 <= hour < 19.0 else 0.0,
                    "is_dinner": 1.0 if 19.0 <= hour < 23.0 else 0.0,
                    "is_late_night": 1.0 if (hour >= 23.0 or hour < 4.0) else 0.0,
                    "is_match_window": 1.0 if 19.5 <= hour <= 23.5 else 0.0,
                    "traffic_ord": traffic_ord,
                    "is_stormy_or_fog": is_storm_fog,
                    "distance_x_traffic": order.distance_km * (traffic_ord + 1.0),
                    "batch_x_distance": float(order.multiple_deliveries) * order.distance_km,
                }
            )
            dense_values["storm_x_zone_density"] = is_storm_fog * dense_values["zone_density_60m"]
            dense_raw = np.array(
                [dense_values[col] for col in DENSE_FEATURE_COLS],
                dtype=np.float32,
            )

        dense_scaled = ((dense_raw - self._scaler_mean) / self._scaler_scale).reshape(1, -1)
        vocabs = self.bundle.pipeline.cat_vocabs
        cat_values = {
            "restaurant_id": order.restaurant_id,
            "zone_id": order.zone_id,
            "rider_id": order.rider_id,
            "city": order.city,
            "city_type": order.city_type,
            "weather": order.weather,
            "traffic_density": order.traffic_density,
            "vehicle_type": order.vehicle_type,
        }
        cat_tensors = {
            col: torch.tensor([vocabs[col].get(cat_values[col], 0)], dtype=torch.long)
            for col in CATEGORICAL_FEATURE_COLS
        }
        return cat_tensors, dense_raw, dense_scaled.astype(np.float32)

    def predict_sync(self, order: OrderFeatures) -> RiskPrediction:
        """Run synchronous single-order CPU inference with fast neural feature attribution."""
        t0 = time.perf_counter()
        cat_tensors, dense_raw, dense_np = self._order_to_arrays(order)
        if (
            order.kitchen_note_embedding is not None
            and len(order.kitchen_note_embedding) == TEXT_EMBEDDING_DIM
        ):
            text_np = np.array(order.kitchen_note_embedding, dtype=np.float32).reshape(
                1, TEXT_EMBEDDING_DIM
            )
        else:
            text_np = self._encode_note_fast(order.kitchen_note)

        with torch.inference_mode():
            dense_t = torch.from_numpy(dense_np)
            text_t = torch.from_numpy(text_np)
            delay_pred, breach_logit = self.bundle.model(cat_tensors, dense_t, text_t)
            raw_logit = float(breach_logit.item())
            pred_delay = float(delay_pred.item())

        ig_signed = self._integrated_gradients_dense(cat_tensors, dense_np, text_np, steps=8)
        top_idx = np.argsort(np.abs(ig_signed))[::-1][:3]
        drivers = [
            f"{DENSE_FEATURE_COLS[int(idx)]}={float(dense_raw[int(idx)]):.2f} ({float(ig_signed[int(idx)]):+.2f}m)"
            for idx in top_idx
        ]

        prob = float(
            calibrate_logits(
                np.array([raw_logit]),
                self.bundle.temperature,
                self.bundle.calibration_bias,
            )[0]
        )
        risk_band: str = "HIGH" if prob >= 0.60 else ("MEDIUM" if prob >= 0.30 else "LOW")
        interval_low: float | None = None
        interval_high: float | None = None
        interval_cov: float | None = None
        if self.bundle.conformal_q90 is not None:
            q_hat = float(self.bundle.conformal_q90)
            interval_low = round(pred_delay - q_hat, 2)
            interval_high = round(pred_delay + q_hat, 2)
            interval_cov = round(float(self.bundle.conformal_coverage), 2)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RiskPrediction(
            order_id=order.order_id,
            predicted_delay_min=round(pred_delay, 2),
            sla_breach_probability=round(prob, 4),
            risk_band=cast("Literal['LOW', 'MEDIUM', 'HIGH']", risk_band),
            top_drivers=drivers[:3],
            model_version=f"orderpulse-net-{self.bundle.version}",
            latency_ms=round(elapsed_ms, 2),
            delay_interval_low=interval_low,
            delay_interval_high=interval_high,
            delay_interval_coverage=interval_cov,
        )

    async def predict(self, order: OrderFeatures) -> RiskPrediction:
        """Asynchronously execute CPU-bound model inference off the event loop.

        Args:
            order: Typed order features.

        Returns:
            Calibrated ``RiskPrediction`` output.
        """
        return await asyncio.to_thread(self.predict_sync, order)
