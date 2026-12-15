"""Vectorised geospatial calculations."""

from typing import cast

import numpy as np
from numpy.typing import NDArray

EARTH_RADIUS_KM = 6371.0


def haversine_km(
    lat1: NDArray[np.floating],
    lon1: NDArray[np.floating],
    lat2: NDArray[np.floating],
    lon2: NDArray[np.floating],
) -> NDArray[np.float32]:
    """Compute straight-line spherical distance in kilometres using Haversine formula.

    Args:
        lat1: Origin latitude array in decimal degrees.
        lon1: Origin longitude array in decimal degrees.
        lat2: Destination latitude array in decimal degrees.
        lon2: Destination longitude array in decimal degrees.

    Returns:
        Array of great-circle distances in kilometres as ``float32``.
    """
    phi1 = np.radians(np.asarray(lat1, dtype=np.float64))
    phi2 = np.radians(np.asarray(lat2, dtype=np.float64))
    dphi = np.radians(np.asarray(lat2, dtype=np.float64) - np.asarray(lat1, dtype=np.float64))
    dlambda = np.radians(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * (np.sin(dlambda / 2.0) ** 2)
    a_clipped = np.clip(a, 0.0, 1.0)
    dist = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a_clipped))
    return cast(NDArray[np.float32], dist.astype(np.float32))


def cosine_similarity_numpy(vec_a: NDArray[np.floating], vec_b: NDArray[np.floating]) -> float:
    """Compute cosine similarity between two 1-D vectors using pure NumPy.

    Args:
        vec_a: First vector.
        vec_b: Second vector.

    Returns:
        Cosine similarity in ``[-1.0, 1.0]``. Returns ``0.0`` if either norm is zero.
    """
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)
