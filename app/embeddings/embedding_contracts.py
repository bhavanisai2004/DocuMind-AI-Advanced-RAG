"""Provider-independent embedding interface and strict response validation contracts (M03-C)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Protocol, Sequence, runtime_checkable

from app.chunking.semantic_similarity import SemanticSimilarityError, validate_vector

EMBEDDING_CONTRACT_SCHEMA_VERSION = "1.0.0"

EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED = "NOT_CONFIGURED"
EMBEDDING_PROVIDER_STATUS_MOCK_ONLY = "MOCK_ONLY"
EMBEDDING_PROVIDER_STATUS_CONFIGURED = "CONFIGURED"

MOCK_PROVIDER_CLASSIFICATION = "MOCK_ONLY"
REAL_PROVIDER_CLASSIFICATION = "CONFIGURED_PROVIDER"

VALID_PROVIDER_STATUSES = frozenset(
    {
        EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED,
        EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
        EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    }
)


class EmbeddingError(RuntimeError):
    """Base error for embedding provider contracts, execution, and validation."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when embedding provider configuration or metadata is invalid."""


class EmbeddingProviderNotConfiguredError(EmbeddingConfigError):
    """Raised when semantic execution is attempted without a configured real provider."""


class EmbeddingValidationError(EmbeddingError):
    """Raised when embedding inputs or returned vectors fail strict contract validation."""


class EmbeddingProviderExecutionError(EmbeddingError):
    """Raised when an embedding provider call fails during execution."""


def _is_positive_non_bool_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EmbeddingConfigError(f"{field_name} must be a non-empty string, got {value!r}.")
    return value


_FORBIDDEN_SECRET_KEY_TOKENS = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "authorization",
    "auth_header",
    "private_key",
    "access_key",
)


def _reject_secret_keys(obj: Any, *, path: str = "provider_config") -> None:
    """Ensure credentials, API keys, and tokens never enter provider metadata or fingerprints."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_lower = str(k).lower().replace("-", "_")
            if any(tok in key_lower for tok in _FORBIDDEN_SECRET_KEY_TOKENS):
                raise EmbeddingConfigError(
                    f"Forbidden secret/credential key {k!r} in {path}; secrets must never be fingerprinted."
                )
            _reject_secret_keys(v, path=f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _reject_secret_keys(item, path=f"{path}[{idx}]")


@dataclass(frozen=True)
class EmbeddingProviderMetadata:
    """Immutable identity, versioning, dimensionality, and fingerprint contract for a provider."""

    provider_id: str
    model_id: str
    model_revision: str
    embedding_dimension: int
    provider_status: str = EMBEDDING_PROVIDER_STATUS_CONFIGURED
    is_mock: bool = False
    normalization_mode: str = "provider_defined"
    provider_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.provider_id, "provider_id")
        _require_non_empty_str(self.model_id, "model_id")
        _require_non_empty_str(self.model_revision, "model_revision")
        if not _is_positive_non_bool_int(self.embedding_dimension):
            raise EmbeddingConfigError(
                f"embedding_dimension must be a positive integer, got {self.embedding_dimension!r}."
            )
        if self.provider_status not in VALID_PROVIDER_STATUSES:
            raise EmbeddingConfigError(
                f"provider_status must be one of {sorted(VALID_PROVIDER_STATUSES)}, got {self.provider_status!r}."
            )
        if not isinstance(self.is_mock, bool):
            raise EmbeddingConfigError(f"is_mock must be bool, got {self.is_mock!r}.")
        if self.is_mock and self.provider_status != EMBEDDING_PROVIDER_STATUS_MOCK_ONLY:
            raise EmbeddingConfigError(
                "Mock embedding providers must declare provider_status='MOCK_ONLY'."
            )
        if not self.is_mock and self.provider_status == EMBEDDING_PROVIDER_STATUS_MOCK_ONLY:
            raise EmbeddingConfigError(
                "Non-mock providers cannot use provider_status='MOCK_ONLY'."
            )
        _require_non_empty_str(self.normalization_mode, "normalization_mode")
        if not isinstance(self.provider_config, dict):
            raise EmbeddingConfigError("provider_config must be a dictionary.")
        _reject_secret_keys(self.provider_config)

    @property
    def classification(self) -> str:
        """Explicit classification marker distinguishing mock vectors from configured providers."""
        return MOCK_PROVIDER_CLASSIFICATION if self.is_mock else REAL_PROVIDER_CLASSIFICATION

    def canonical_payload(self) -> dict[str, Any]:
        """Return canonical serializable metadata fields used for deterministic fingerprinting."""
        return {
            "contract_schema_version": EMBEDDING_CONTRACT_SCHEMA_VERSION,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "embedding_dimension": self.embedding_dimension,
            "provider_status": self.provider_status,
            "is_mock": self.is_mock,
            "classification": self.classification,
            "normalization_mode": self.normalization_mode,
            "provider_config": self.provider_config,
        }

    def compute_provider_fingerprint(self) -> str:
        """Compute deterministic SHA-256 hex digest binding provider, model, revision, and dimension."""
        canonical = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize provider metadata together with its SHA-256 fingerprint."""
        payload = self.canonical_payload()
        payload["provider_config_sha256"] = self.compute_provider_fingerprint()
        return payload


@dataclass(frozen=True)
class EmbeddingBatchRequest:
    """Ordered embedding request tracking exact input positions."""

    texts: tuple[str, ...]
    input_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.texts, (list, tuple)) or not self.texts:
            raise EmbeddingValidationError("texts must be a non-empty list or tuple of strings.")
        coerced_texts = tuple(self.texts)
        for idx, text in enumerate(coerced_texts):
            if not isinstance(text, str) or not text:
                raise EmbeddingValidationError(
                    f"texts[{idx}] must be a non-empty string, got {text!r}."
                )
        object.__setattr__(self, "texts", coerced_texts)
        if not self.input_indices:
            object.__setattr__(self, "input_indices", tuple(range(len(coerced_texts))))
        else:
            coerced_indices = tuple(self.input_indices)
            if len(coerced_indices) != len(coerced_texts):
                raise EmbeddingValidationError(
                    "input_indices length must match texts length."
                )
            for idx, pos in enumerate(coerced_indices):
                if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0:
                    raise EmbeddingValidationError(
                        f"input_indices[{idx}] must be a non-negative integer, got {pos!r}."
                    )
            object.__setattr__(self, "input_indices", coerced_indices)


@dataclass(frozen=True)
class EmbeddingBatchResponse:
    """Ordered embedding response bound to provider metadata and explicit mock marker."""

    vectors: tuple[tuple[float, ...], ...]
    metadata: EmbeddingProviderMetadata
    ordered_indices: tuple[int, ...]
    is_mock: bool = False
    classification: str = REAL_PROVIDER_CLASSIFICATION


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by all mock or real M04 embedding providers."""

    @property
    def metadata(self) -> EmbeddingProviderMetadata:
        """Return immutable provider metadata contract."""
        ...

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingBatchResponse:
        """Return ordered vector embeddings corresponding 1-to-1 to ``texts``."""
        ...


class BaseEmbeddingProvider(ABC):
    """Abstract base class for embedding providers sharing metadata exposure."""

    @property
    @abstractmethod
    def metadata(self) -> EmbeddingProviderMetadata:
        """Return immutable provider metadata contract."""

    @abstractmethod
    def embed_batch(self, texts: Sequence[str]) -> EmbeddingBatchResponse:
        """Embed an ordered batch of non-empty text units."""


def validate_numeric_vector(
    vector: Sequence[Any],
    *,
    expected_dimension: int | None = None,
    vector_label: str = "vector",
) -> tuple[float, ...]:
    """Validate finite numeric type, non-bool elements, non-zero norm, and optional dimension."""
    try:
        validated = validate_vector(vector, name=vector_label)
    except SemanticSimilarityError as exc:
        raise EmbeddingValidationError(str(exc)) from exc

    if expected_dimension is not None:
        if not _is_positive_non_bool_int(expected_dimension):
            raise EmbeddingConfigError(
                f"expected_dimension must be a positive integer, got {expected_dimension!r}."
            )
        if len(validated) != expected_dimension:
            raise EmbeddingValidationError(
                f"{vector_label} dimension mismatch: expected {expected_dimension}, got {len(validated)}."
            )
    return validated


def validate_embedding_batch_response(
    request: EmbeddingBatchRequest,
    response: EmbeddingBatchResponse,
    *,
    expected_metadata: EmbeddingProviderMetadata | None = None,
) -> EmbeddingBatchResponse:
    """Strictly verify response presence, metadata consistency, order alignment, and vectors."""
    if not isinstance(response, EmbeddingBatchResponse):
        raise EmbeddingValidationError(
            f"Provider must return an EmbeddingBatchResponse, got {type(response).__name__}."
        )
    if not isinstance(response.metadata, EmbeddingProviderMetadata):
        raise EmbeddingValidationError("response.metadata must be EmbeddingProviderMetadata.")

    meta = expected_metadata if expected_metadata is not None else response.metadata
    if expected_metadata is not None and (
        response.metadata.compute_provider_fingerprint() != expected_metadata.compute_provider_fingerprint()
    ):
        raise EmbeddingValidationError(
            "Provider response metadata fingerprint does not match declared provider metadata."
        )

    if response.is_mock != meta.is_mock or response.classification != meta.classification:
        raise EmbeddingValidationError(
            "Provider response mock/classification flags do not match provider metadata."
        )

    if tuple(response.ordered_indices) != request.input_indices:
        raise EmbeddingValidationError(
            f"Embedding response ordering mismatch: expected {request.input_indices}, "
            f"got {tuple(response.ordered_indices)}."
        )

    if not isinstance(response.vectors, (list, tuple)):
        raise EmbeddingValidationError("response.vectors must be a list or tuple.")
    if len(response.vectors) != len(request.texts):
        raise EmbeddingValidationError(
            f"Embedding response count mismatch: requested {len(request.texts)} texts, "
            f"received {len(response.vectors)} vector(s)."
        )

    validated_vectors = tuple(
        validate_numeric_vector(
            vec,
            expected_dimension=meta.embedding_dimension,
            vector_label=f"response.vectors[{idx}]",
        )
        for idx, vec in enumerate(response.vectors)
    )
    return EmbeddingBatchResponse(
        vectors=validated_vectors,
        metadata=meta,
        ordered_indices=request.input_indices,
        is_mock=meta.is_mock,
        classification=meta.classification,
    )


def embed_texts_validated(
    provider: EmbeddingProvider,
    texts: Sequence[str],
) -> EmbeddingBatchResponse:
    """Request ordered embeddings from a provider and strictly validate every response invariant."""
    if provider is None:
        raise EmbeddingProviderNotConfiguredError(
            "No embedding provider configured; cannot compute embeddings."
        )
    if not isinstance(provider, EmbeddingProvider):
        raise EmbeddingConfigError(
            f"Object {type(provider).__name__} does not satisfy EmbeddingProvider contract."
        )
    meta = provider.metadata
    if not isinstance(meta, EmbeddingProviderMetadata):
        raise EmbeddingConfigError("provider.metadata must be an EmbeddingProviderMetadata instance.")
    if meta.provider_status == EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED:
        raise EmbeddingProviderNotConfiguredError(
            f"Provider {meta.provider_id!r} has status NOT_CONFIGURED."
        )

    request = EmbeddingBatchRequest(texts=tuple(texts))
    try:
        raw_response = provider.embed_batch(request.texts)
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingProviderExecutionError(
            f"Embedding provider {meta.provider_id!r} failed during embed_batch: {exc}"
        ) from exc

    return validate_embedding_batch_response(
        request,
        raw_response,
        expected_metadata=meta,
    )


__all__ = [
    "EMBEDDING_CONTRACT_SCHEMA_VERSION",
    "EMBEDDING_PROVIDER_STATUS_CONFIGURED",
    "EMBEDDING_PROVIDER_STATUS_MOCK_ONLY",
    "EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED",
    "MOCK_PROVIDER_CLASSIFICATION",
    "REAL_PROVIDER_CLASSIFICATION",
    "VALID_PROVIDER_STATUSES",
    "BaseEmbeddingProvider",
    "EmbeddingBatchRequest",
    "EmbeddingBatchResponse",
    "EmbeddingConfigError",
    "EmbeddingError",
    "EmbeddingProvider",
    "EmbeddingProviderExecutionError",
    "EmbeddingProviderMetadata",
    "EmbeddingProviderNotConfiguredError",
    "EmbeddingValidationError",
    "embed_texts_validated",
    "validate_embedding_batch_response",
    "validate_numeric_vector",
]
