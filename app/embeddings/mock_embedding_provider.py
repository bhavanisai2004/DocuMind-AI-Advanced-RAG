"""Deterministic synthetic mock embedding provider for M03-C unit tests and synthetic demos."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
    MOCK_PROVIDER_CLASSIFICATION,
    BaseEmbeddingProvider,
    EmbeddingBatchResponse,
    EmbeddingConfigError,
    EmbeddingProviderMetadata,
    EmbeddingValidationError,
    validate_numeric_vector,
)


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Explicit MOCK_ONLY embedding provider driven strictly by caller-supplied synthetic vectors.

    Never generates real semantic representations and must never be used to publish
    approved real-corpus semantic chunk artifacts or measure retrieval quality.
    """

    def __init__(
        self,
        vector_map: Mapping[str, Sequence[float]] | None = None,
        *,
        vector_fn: Callable[[int, str], Sequence[float]] | None = None,
        provider_id: str = "mock_synthetic_provider",
        model_id: str = "mock_synthetic_model",
        model_revision: str = "0.0.0-mock",
        embedding_dimension: int | None = None,
        allow_whitespace_fallback: bool = True,
        provider_config: dict[str, object] | None = None,
    ) -> None:
        if vector_map is None and vector_fn is None:
            raise EmbeddingConfigError(
                "MockEmbeddingProvider requires explicit vector_map or vector_fn."
            )
        if vector_map is not None and not isinstance(vector_map, Mapping):
            raise EmbeddingConfigError("vector_map must be a mapping from text to numeric vector.")

        validated_map: dict[str, tuple[float, ...]] = {}
        inferred_dim = embedding_dimension
        if vector_map is not None:
            for key, raw_vec in vector_map.items():
                if not isinstance(key, str) or not key:
                    raise EmbeddingConfigError("All vector_map keys must be non-empty strings.")
                vec = validate_numeric_vector(
                    raw_vec,
                    expected_dimension=inferred_dim,
                    vector_label=f"vector_map[{key!r}]",
                )
                if inferred_dim is None:
                    inferred_dim = len(vec)
                validated_map[key] = vec

        if inferred_dim is None:
            raise EmbeddingConfigError(
                "embedding_dimension must be specified when vector_map is empty or omitted."
            )

        self._vector_map = validated_map
        self._normalized_map: dict[str, tuple[float, ...]] = {}
        if allow_whitespace_fallback:
            for key, vec in validated_map.items():
                collapsed = " ".join(key.split())
                if collapsed and collapsed not in self._normalized_map:
                    self._normalized_map[collapsed] = vec
        self._vector_fn = vector_fn
        self._allow_whitespace_fallback = allow_whitespace_fallback
        cfg_extra = dict(provider_config) if provider_config is not None else {}
        cfg_extra.setdefault("classification", MOCK_PROVIDER_CLASSIFICATION)

        self._metadata = EmbeddingProviderMetadata(
            provider_id=provider_id,
            model_id=model_id,
            model_revision=model_revision,
            embedding_dimension=inferred_dim,
            provider_status=EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
            is_mock=True,
            normalization_mode="synthetic_explicit_vectors",
            provider_config=cfg_extra,
        )

    @property
    def metadata(self) -> EmbeddingProviderMetadata:
        """Return immutable MOCK_ONLY metadata contract."""
        return self._metadata

    def _lookup_vector(self, index: int, text: str) -> Sequence[float]:
        if text in self._vector_map:
            return self._vector_map[text]
        if self._allow_whitespace_fallback:
            stripped = text.strip()
            if stripped in self._vector_map:
                return self._vector_map[stripped]
            collapsed = " ".join(text.split())
            if collapsed in self._normalized_map:
                return self._normalized_map[collapsed]
        if self._vector_fn is not None:
            return self._vector_fn(index, text)
        raise EmbeddingValidationError(
            f"MockEmbeddingProvider missing synthetic embedding for unit[{index}]: {text!r}."
        )

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingBatchResponse:
        """Return ordered synthetic vectors strictly tagged as MOCK_ONLY."""
        if not isinstance(texts, (list, tuple)) or not texts:
            raise EmbeddingValidationError("texts must be a non-empty sequence of strings.")
        vectors = tuple(
            validate_numeric_vector(
                self._lookup_vector(idx, text),
                expected_dimension=self._metadata.embedding_dimension,
                vector_label=f"mock_vector[{idx}]",
            )
            for idx, text in enumerate(texts)
        )
        return EmbeddingBatchResponse(
            vectors=vectors,
            metadata=self._metadata,
            ordered_indices=tuple(range(len(texts))),
            is_mock=True,
            classification=MOCK_PROVIDER_CLASSIFICATION,
        )


__all__ = ["MockEmbeddingProvider"]
