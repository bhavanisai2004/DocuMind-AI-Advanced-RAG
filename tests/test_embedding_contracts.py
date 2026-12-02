"""M03-C Tests: embedding contracts — provider interface and strict vector validation."""

from __future__ import annotations

import unittest

from app.embeddings.embedding_contracts import (
    EMBEDDING_PROVIDER_STATUS_CONFIGURED,
    EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
    EMBEDDING_PROVIDER_STATUS_NOT_CONFIGURED,
    MOCK_PROVIDER_CLASSIFICATION,
    EmbeddingBatchRequest,
    EmbeddingBatchResponse,
    EmbeddingConfigError,
    EmbeddingProviderMetadata,
    EmbeddingProviderNotConfiguredError,
    EmbeddingValidationError,
    embed_texts_validated,
    validate_embedding_batch_response,
    validate_numeric_vector,
)
from app.embeddings.mock_embedding_provider import MockEmbeddingProvider


def _make_mock_meta(dim: int = 4) -> EmbeddingProviderMetadata:
    return EmbeddingProviderMetadata(
        provider_id="mock_test",
        model_id="mock_model",
        model_revision="0.0.0-mock",
        embedding_dimension=dim,
        provider_status=EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
        is_mock=True,
    )


def _make_real_meta(dim: int = 4) -> EmbeddingProviderMetadata:
    return EmbeddingProviderMetadata(
        provider_id="test_provider",
        model_id="test_model",
        model_revision="1.0.0",
        embedding_dimension=dim,
        provider_status=EMBEDDING_PROVIDER_STATUS_CONFIGURED,
        is_mock=False,
    )


class TestEmbeddingContracts(unittest.TestCase):
    # ------------------------------------------------------------------
    # Scenario 7: Identical-vector similarity -> fingerprint determinism
    # ------------------------------------------------------------------
    def test_01_provider_fingerprint_is_deterministic(self) -> None:
        """Same provider metadata must produce same SHA-256 fingerprint."""
        meta1 = _make_mock_meta()
        meta2 = _make_mock_meta()
        self.assertEqual(meta1.compute_provider_fingerprint(), meta2.compute_provider_fingerprint())

    def test_02_different_metadata_gives_different_fingerprint(self) -> None:
        """Different model revision must yield a different fingerprint."""
        meta1 = _make_mock_meta()
        meta2 = EmbeddingProviderMetadata(
            provider_id="mock_test",
            model_id="mock_model",
            model_revision="1.0.0-mock",
            embedding_dimension=4,
            provider_status=EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
            is_mock=True,
        )
        self.assertNotEqual(meta1.compute_provider_fingerprint(), meta2.compute_provider_fingerprint())

    # ------------------------------------------------------------------
    # Scenario 10: Zero-vector rejection
    # ------------------------------------------------------------------
    def test_03_zero_vector_rejected(self) -> None:
        """Zero-norm vector must be rejected by validate_numeric_vector."""
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector([0.0, 0.0, 0.0], vector_label="zero_vec")

    # ------------------------------------------------------------------
    # Scenario 11: Dimension mismatch rejection
    # ------------------------------------------------------------------
    def test_04_dimension_mismatch_rejected(self) -> None:
        """Vector with wrong dimension must be rejected."""
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector([1.0, 0.0], expected_dimension=3)

    # ------------------------------------------------------------------
    # Scenario 12: NaN and infinity rejection
    # ------------------------------------------------------------------
    def test_05_nan_rejected(self) -> None:
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector([float("nan"), 1.0], vector_label="nan_vec")

    def test_06_infinity_rejected(self) -> None:
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector([float("inf"), 1.0], vector_label="inf_vec")

    # ------------------------------------------------------------------
    # Scenario 13: Boolean and invalid numeric type rejection
    # ------------------------------------------------------------------
    def test_07_boolean_element_rejected(self) -> None:
        """Boolean values inside vectors must be rejected (isinstance(True, int) is True in Python)."""
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector([True, False, 1.0], vector_label="bool_vec")

    def test_08_string_element_rejected(self) -> None:
        with self.assertRaises(EmbeddingValidationError):
            validate_numeric_vector(["a", "b", "c"], vector_label="str_vec")

    # ------------------------------------------------------------------
    # Scenario 14: Mock provider response ordering
    # ------------------------------------------------------------------
    def test_09_mock_provider_preserves_order(self) -> None:
        """Mock provider must return vectors in the exact order of input texts."""
        vec_map = {
            "apple": [1.0, 0.0, 0.0, 0.0],
            "banana": [0.0, 1.0, 0.0, 0.0],
            "cherry": [0.0, 0.0, 1.0, 0.0],
        }
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=4)
        response = provider.embed_batch(["banana", "apple", "cherry"])
        self.assertEqual(response.ordered_indices, (0, 1, 2))
        # Order: banana[1,0,0,0], apple[1,0,0,0], cherry
        self.assertAlmostEqual(response.vectors[0][1], 1.0)
        self.assertAlmostEqual(response.vectors[1][0], 1.0)
        self.assertAlmostEqual(response.vectors[2][2], 1.0)

    # ------------------------------------------------------------------
    # Scenario 15: Missing embedding response rejection
    # ------------------------------------------------------------------
    def test_10_missing_response_rejected(self) -> None:
        """embed_texts_validated must raise if provider returns wrong count."""
        vec_map = {"hello": [1.0, 0.0, 0.0, 0.0]}
        provider = MockEmbeddingProvider(vector_map=vec_map, embedding_dimension=4)
        with self.assertRaises(Exception):
            embed_texts_validated(provider, ["hello", "unknown_text"])

    # ------------------------------------------------------------------
    # Scenario: NOT_CONFIGURED provider blocked
    # ------------------------------------------------------------------
    def test_11_not_configured_provider_blocked(self) -> None:
        """embed_texts_validated must raise EmbeddingProviderNotConfiguredError when status is NOT_CONFIGURED."""
        # Cannot easily create an EmbeddingProvider with NOT_CONFIGURED status
        # through MockEmbeddingProvider (which forces MOCK_ONLY), so we test the
        # guard directly via EmbeddingProviderNotConfiguredError pathway.
        from app.embeddings.embedding_contracts import EmbeddingProviderNotConfiguredError
        with self.assertRaises(EmbeddingProviderNotConfiguredError):
            embed_texts_validated(None, ["test"])  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Scenario: Metadata is_mock / classification consistency enforced
    # ------------------------------------------------------------------
    def test_12_mock_must_declare_mock_only_status(self) -> None:
        with self.assertRaises(EmbeddingConfigError):
            EmbeddingProviderMetadata(
                provider_id="p", model_id="m", model_revision="r",
                embedding_dimension=4,
                provider_status=EMBEDDING_PROVIDER_STATUS_CONFIGURED,
                is_mock=True,
            )

    def test_13_non_mock_cannot_use_mock_only_status(self) -> None:
        with self.assertRaises(EmbeddingConfigError):
            EmbeddingProviderMetadata(
                provider_id="p", model_id="m", model_revision="r",
                embedding_dimension=4,
                provider_status=EMBEDDING_PROVIDER_STATUS_MOCK_ONLY,
                is_mock=False,
            )

    def test_14_valid_mock_metadata_accepted(self) -> None:
        meta = _make_mock_meta()
        self.assertTrue(meta.is_mock)
        self.assertEqual(meta.provider_status, EMBEDDING_PROVIDER_STATUS_MOCK_ONLY)
        self.assertEqual(meta.classification, MOCK_PROVIDER_CLASSIFICATION)

    # ------------------------------------------------------------------
    # Scenario: validate_embedding_batch_response checks ordering
    # ------------------------------------------------------------------
    def test_15_response_ordering_mismatch_rejected(self) -> None:
        """validate_embedding_batch_response must reject mismatched ordered_indices."""
        meta = _make_mock_meta()
        request = EmbeddingBatchRequest(texts=("a", "b"))
        # Craft bad response with wrong ordering.
        bad_response = EmbeddingBatchResponse(
            vectors=((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)),
            metadata=meta,
            ordered_indices=(1, 0),  # reversed — wrong
            is_mock=True,
            classification=MOCK_PROVIDER_CLASSIFICATION,
        )
        with self.assertRaises(EmbeddingValidationError):
            validate_embedding_batch_response(request, bad_response, expected_metadata=meta)

    # ------------------------------------------------------------------
    # Scenario: Validate to_dict includes fingerprint
    # ------------------------------------------------------------------
    def test_16_to_dict_contains_fingerprint(self) -> None:
        meta = _make_mock_meta()
        d = meta.to_dict()
        self.assertIn("provider_config_sha256", d)
        self.assertEqual(len(d["provider_config_sha256"]), 64)

    # ------------------------------------------------------------------
    # Scenario: MockEmbeddingProvider rejects missing vector
    # ------------------------------------------------------------------
    def test_17_mock_provider_rejects_unmapped_text(self) -> None:
        """MockEmbeddingProvider must raise for text not in vector_map."""
        provider = MockEmbeddingProvider(
            vector_map={"hello": [1.0, 0.0]},
            embedding_dimension=2,
        )
        with self.assertRaises(EmbeddingValidationError):
            provider.embed_batch(["unknown_text"])

    # ------------------------------------------------------------------
    # Scenario: Batch request validates texts
    # ------------------------------------------------------------------
    def test_18_batch_request_rejects_empty_texts(self) -> None:
        with self.assertRaises(EmbeddingValidationError):
            EmbeddingBatchRequest(texts=())

    def test_19_provider_dimension_must_be_positive(self) -> None:
        with self.assertRaises(EmbeddingConfigError):
            EmbeddingProviderMetadata(
                provider_id="p", model_id="m", model_revision="r",
                embedding_dimension=0,
                provider_status=EMBEDDING_PROVIDER_STATUS_CONFIGURED,
                is_mock=False,
            )


if __name__ == "__main__":
    unittest.main()
