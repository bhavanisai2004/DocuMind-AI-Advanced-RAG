"""Pure Python standard-library cosine similarity and vector math utilities (M03-C / M03-C-FIX-01).

Supported numerical contract:
- Vectors must be non-empty lists/tuples of non-bool finite ``int``/``float`` values.
- Euclidean magnitude must be finite and ``>= sys.float_info.min`` (rejects zero-norm,
  subnormal-norm underflow, and ``math.hypot`` overflow).
- ``cosine_similarity`` scales each vector by its maximum coordinate magnitude before computing
  unit directions to prevent intermediate overflow/underflow across extreme normal ranges.
- ``dot_product`` rejects nonzero products that underflow below ``sys.float_info.min``
  (including flush-to-zero) and overflows, while preserving exact zeros from orthogonal vectors
  (``a == 0`` or ``b == 0``) and mathematical cancellation (``math.fsum(...) == 0.0``).
"""

from __future__ import annotations

import math
import sys
from typing import Any, Sequence

MIN_SUPPORTED_NORMAL_NORM: float = sys.float_info.min
MIN_SUPPORTED_NORMAL_PRODUCT: float = sys.float_info.min
COSINE_BOUND_TOLERANCE: float = 1e-12


class SemanticSimilarityError(ValueError):
    """Raised when vector inputs fail dimensionality, type, finiteness, scale, or norm validation."""


def validate_vector(vector: Sequence[Any], *, name: str = "vector") -> tuple[float, ...]:
    """Validate and coerce a numeric vector into a finite normal-magnitude tuple of floats.

    Rejects strings, bytes, mappings, empty sequences, booleans, non-numeric items,
    integer-to-float conversion overflow, NaN/infinity, zero-norm vectors, and
    subnormal-magnitude vectors (< ``sys.float_info.min``).
    """
    if isinstance(vector, (str, bytes, bytearray, dict)) or not isinstance(vector, (list, tuple)):
        raise SemanticSimilarityError(
            f"{name} must be a list or tuple of numbers, got {type(vector).__name__}."
        )
    if not vector:
        raise SemanticSimilarityError(f"{name} must not be empty.")

    values: list[float] = []
    for idx, item in enumerate(vector):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SemanticSimilarityError(
                f"{name}[{idx}] must be int or float (bool excluded), got {type(item).__name__}."
            )
        try:
            val = float(item)
        except OverflowError as exc:
            raise SemanticSimilarityError(
                f"{name}[{idx}] overflowed float conversion."
            ) from exc
        if not math.isfinite(val):
            raise SemanticSimilarityError(
                f"{name}[{idx}] must be finite (non-NaN and non-infinite), got {item!r}."
            )
        values.append(val)

    magnitude = math.hypot(*values)
    if not math.isfinite(magnitude):
        raise SemanticSimilarityError(
            f"{name} Euclidean norm overflowed finite IEEE-754 floating-point range."
        )
    if magnitude == 0.0:
        raise SemanticSimilarityError(
            f"{name} must have a finite, strictly positive Euclidean norm."
        )
    if magnitude < MIN_SUPPORTED_NORMAL_NORM:
        raise SemanticSimilarityError(
            f"{name} Euclidean norm ({magnitude!r}) is below minimum supported normal float "
            f"({MIN_SUPPORTED_NORMAL_NORM!r}); subnormal vectors are rejected fail-closed."
        )
    return tuple(values)


def validate_vector_pair(
    vector_a: Sequence[Any],
    vector_b: Sequence[Any],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate two vectors and verify they share the exact same non-zero dimension."""
    vec_a = validate_vector(vector_a, name="vector_a")
    vec_b = validate_vector(vector_b, name="vector_b")
    if len(vec_a) != len(vec_b):
        raise SemanticSimilarityError(
            f"Vector dimension mismatch: len(vector_a)={len(vec_a)} != len(vector_b)={len(vec_b)}."
        )
    return vec_a, vec_b


def dot_product(vector_a: Sequence[Any], vector_b: Sequence[Any]) -> float:
    """Compute validated dot product ``sum(a_i * b_i)`` with explicit overflow/underflow checks.

    Conservative underflow policy:
    - If either factor ``a == 0.0`` or ``b == 0.0``, the term is exact ``0.0`` (preserves orthogonal vectors).
    - If both ``a != 0.0`` and ``b != 0.0``, rejects products that overflow to non-finite values or
      underflow below ``MIN_SUPPORTED_NORMAL_PRODUCT`` (including flush-to-zero).
    - Exact cancellation across nonzero normal products (e.g. ``1.0 + (-1.0) == 0.0``) is preserved.
    """
    vec_a, vec_b = validate_vector_pair(vector_a, vector_b)
    products: list[float] = []
    for idx, (a, b) in enumerate(zip(vec_a, vec_b)):
        if a == 0.0 or b == 0.0:
            products.append(0.0)
            continue
        prod = a * b
        if not math.isfinite(prod):
            raise SemanticSimilarityError(
                f"Dot product overflowed to a non-finite value at coordinate {idx}."
            )
        if abs(prod) < MIN_SUPPORTED_NORMAL_PRODUCT:
            raise SemanticSimilarityError(
                f"Dot product underflowed below minimum supported normal float at coordinate {idx} "
                f"(a={a!r}, b={b!r}, product={prod!r})."
            )
        products.append(prod)

    try:
        result = math.fsum(products)
    except OverflowError as exc:
        raise SemanticSimilarityError("Dot product summation overflowed to a non-finite value.") from exc
    if not math.isfinite(result):
        raise SemanticSimilarityError("Dot product overflowed to a non-finite value.")
    return float(result)


def vector_magnitude(vector: Sequence[Any]) -> float:
    """Compute the overflow-safe, normal-range Euclidean L2 norm ``||v||``."""
    vec = validate_vector(vector, name="vector")
    return math.hypot(*vec)


def _scale_to_unit_max(vec: tuple[float, ...], *, name: str) -> tuple[float, ...]:
    """Scale a validated vector by its maximum coordinate magnitude for intermediate stability."""
    scale = max(abs(x) for x in vec)
    if not math.isfinite(scale) or scale <= 0.0:
        raise SemanticSimilarityError(f"{name} has invalid scale factor {scale!r}.")
    return tuple(x / scale for x in vec)


def cosine_similarity(vector_a: Sequence[Any], vector_b: Sequence[Any]) -> float:
    """Compute numerically stable cosine similarity in ``[-1.0, 1.0]``.

    Scales each validated vector by its largest absolute coordinate before computing its unit
    direction so extreme normal scales (e.g. ``1e-307`` or ``1e307``) never suffer intermediate
    overflow or underflow. Only clamps rounding drift within ``COSINE_BOUND_TOLERANCE`` (``1e-12``).
    """
    vec_a, vec_b = validate_vector_pair(vector_a, vector_b)
    scaled_a = _scale_to_unit_max(vec_a, name="vector_a")
    scaled_b = _scale_to_unit_max(vec_b, name="vector_b")
    norm_a = math.hypot(*scaled_a)
    norm_b = math.hypot(*scaled_b)
    if not math.isfinite(norm_a) or norm_a <= 0.0 or not math.isfinite(norm_b) or norm_b <= 0.0:
        raise SemanticSimilarityError("Scaled vector norm became invalid during cosine similarity.")

    raw = math.fsum((a / norm_a) * (b / norm_b) for a, b in zip(scaled_a, scaled_b))
    if not math.isfinite(raw):
        raise SemanticSimilarityError("Cosine similarity produced a non-finite value.")
    if 1.0 < raw <= 1.0 + COSINE_BOUND_TOLERANCE:
        return 1.0
    if -1.0 - COSINE_BOUND_TOLERANCE <= raw < -1.0:
        return -1.0
    if raw < -1.0 or raw > 1.0:
        raise SemanticSimilarityError(
            f"Cosine similarity {raw!r} fell outside numerical tolerance [-1.0, 1.0]."
        )
    return float(raw)


def cosine_distance(vector_a: Sequence[Any], vector_b: Sequence[Any]) -> float:
    """Compute cosine distance (``1.0 - cosine_similarity``) clamped cleanly to ``[0.0, 2.0]``."""
    sim = cosine_similarity(vector_a, vector_b)
    dist = 1.0 - sim
    if dist < 0.0:
        return 0.0
    if dist > 2.0:
        return 2.0
    return float(dist)


def adjacent_cosine_similarities(vectors: Sequence[Sequence[Any]]) -> list[float]:
    """Compute cosine similarity for every consecutive pair ``(v_i, v_{i+1})`` in an ordered list."""
    if not isinstance(vectors, (list, tuple)):
        raise SemanticSimilarityError("vectors must be a list or tuple of numeric vectors.")
    if not vectors:
        return []

    validated = [validate_vector(vec, name=f"vectors[{idx}]") for idx, vec in enumerate(vectors)]
    dim = len(validated[0])
    for idx, vec in enumerate(validated[1:], start=1):
        if len(vec) != dim:
            raise SemanticSimilarityError(
                f"Inconsistent dimension at vectors[{idx}]: expected {dim}, got {len(vec)}."
            )

    if len(validated) == 1:
        return []
    return [cosine_similarity(validated[idx], validated[idx + 1]) for idx in range(len(validated) - 1)]


__all__ = [
    "COSINE_BOUND_TOLERANCE",
    "MIN_SUPPORTED_NORMAL_NORM",
    "MIN_SUPPORTED_NORMAL_PRODUCT",
    "SemanticSimilarityError",
    "adjacent_cosine_similarities",
    "cosine_distance",
    "cosine_similarity",
    "dot_product",
    "validate_vector",
    "validate_vector_pair",
    "vector_magnitude",
]
