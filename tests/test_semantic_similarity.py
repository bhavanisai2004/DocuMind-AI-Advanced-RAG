"""M03-C Tests: semantic similarity — cosine math, vector validation, adjacent similarities."""

from __future__ import annotations

import math
import unittest

from app.chunking.semantic_similarity import (
    SemanticSimilarityError,
    adjacent_cosine_similarities,
    cosine_distance,
    cosine_similarity,
    dot_product,
    validate_vector,
    vector_magnitude,
)


class TestSemanticSimilarity(unittest.TestCase):
    # ------------------------------------------------------------------
    # Scenario 7: Identical-vector similarity == 1.0
    # ------------------------------------------------------------------
    def test_01_identical_vectors_similarity_one(self) -> None:
        v = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=12)

    # ------------------------------------------------------------------
    # Scenario 8: Orthogonal-vector similarity == 0.0
    # ------------------------------------------------------------------
    def test_02_orthogonal_vectors_similarity_zero(self) -> None:
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0, places=12)

    # ------------------------------------------------------------------
    # Scenario 9: Opposite-vector similarity == -1.0
    # ------------------------------------------------------------------
    def test_03_opposite_vectors_similarity_minus_one(self) -> None:
        a = [1.0, 2.0, 3.0]
        b = [-1.0, -2.0, -3.0]
        self.assertAlmostEqual(cosine_similarity(a, b), -1.0, places=12)

    # ------------------------------------------------------------------
    # Scenario 10: Zero-vector rejection
    # ------------------------------------------------------------------
    def test_04_zero_vector_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            cosine_similarity([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        with self.assertRaises(SemanticSimilarityError):
            validate_vector([0.0, 0.0])

    # ------------------------------------------------------------------
    # Scenario 11: Dimension mismatch rejection
    # ------------------------------------------------------------------
    def test_05_dimension_mismatch_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])

    # ------------------------------------------------------------------
    # Scenario 12: NaN and infinity rejection
    # ------------------------------------------------------------------
    def test_06_nan_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            validate_vector([float("nan"), 1.0])

    def test_07_infinity_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            validate_vector([float("inf"), 1.0])

    # ------------------------------------------------------------------
    # Scenario 13: Boolean and invalid type rejection
    # ------------------------------------------------------------------
    def test_08_boolean_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            validate_vector([True, False, 1.0])

    def test_09_string_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            validate_vector(["a", "b"])

    def test_10_empty_vector_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            validate_vector([])

    # ------------------------------------------------------------------
    # dot_product and magnitude
    # ------------------------------------------------------------------
    def test_11_dot_product_correctness(self) -> None:
        a = [1.0, 2.0, 3.0]
        b = [4.0, 5.0, 6.0]
        self.assertAlmostEqual(dot_product(a, b), 32.0, places=10)

    def test_12_vector_magnitude_correctness(self) -> None:
        v = [3.0, 4.0]
        self.assertAlmostEqual(vector_magnitude(v), 5.0, places=10)

    # ------------------------------------------------------------------
    # cosine_distance
    # ------------------------------------------------------------------
    def test_13_cosine_distance_identical(self) -> None:
        v = [1.0, 2.0]
        self.assertAlmostEqual(cosine_distance(v, v), 0.0, places=12)

    def test_14_cosine_distance_orthogonal(self) -> None:
        self.assertAlmostEqual(cosine_distance([1.0, 0.0], [0.0, 1.0]), 1.0, places=10)

    def test_15_cosine_distance_opposite(self) -> None:
        self.assertAlmostEqual(cosine_distance([1.0, 0.0], [-1.0, 0.0]), 2.0, places=10)

    # ------------------------------------------------------------------
    # adjacent_cosine_similarities
    # ------------------------------------------------------------------
    def test_16_adjacent_similarities_correct_length(self) -> None:
        """N vectors produce N-1 adjacent similarity values."""
        vecs = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        sims = adjacent_cosine_similarities(vecs)
        self.assertEqual(len(sims), 2)

    def test_17_adjacent_similarities_single_vector(self) -> None:
        sims = adjacent_cosine_similarities([[1.0, 0.0]])
        self.assertEqual(sims, [])

    def test_18_adjacent_similarities_empty(self) -> None:
        sims = adjacent_cosine_similarities([])
        self.assertEqual(sims, [])

    def test_19_adjacent_similarities_identical_gives_one(self) -> None:
        v = [1.0, 1.0, 1.0]
        sims = adjacent_cosine_similarities([v, v, v])
        self.assertEqual(len(sims), 2)
        for s in sims:
            self.assertAlmostEqual(s, 1.0, places=10)

    def test_20_adjacent_similarities_dimension_mismatch_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            adjacent_cosine_similarities([[1.0, 0.0], [0.0, 1.0, 0.0]])

    # ------------------------------------------------------------------
    # Numerical clamping for float rounding drift
    # ------------------------------------------------------------------
    def test_21_similarity_clamps_to_valid_range(self) -> None:
        """cosine_similarity must return values in [-1, 1]."""
        for a in [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]:
            for b in [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]:
                sim = cosine_similarity(a, b)
                self.assertGreaterEqual(sim, -1.0)
                self.assertLessEqual(sim, 1.0)

    def test_22_validate_vector_accepts_int_values(self) -> None:
        """Integer values (non-bool) should be accepted as numeric."""
        v = validate_vector([1, 2, 3])
        self.assertIsInstance(v, tuple)
        self.assertEqual(len(v), 3)

    def test_23_dict_input_rejected(self) -> None:
        with self.assertRaises(SemanticSimilarityError):
            validate_vector({"a": 1.0})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
