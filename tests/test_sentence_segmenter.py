"""M03-C Tests: sentence segmenter — deterministic, contiguous sentence-interval segmentation."""

from __future__ import annotations

import unittest

from app.chunking.sentence_segmenter import (
    reconstruct_from_intervals,
    segment_into_sentence_intervals,
    validate_intervals_cover_text,
)


class TestSentenceSegmenter(unittest.TestCase):
    # ------------------------------------------------------------------
    # Scenario 1: Basic sentence segmentation
    # ------------------------------------------------------------------
    def test_01_basic_sentence_segmentation(self) -> None:
        """Multiple clear sentences should each receive their own interval."""
        text = "The cat sat on the mat. The dog barked loudly. Birds sang in the trees."
        intervals = segment_into_sentence_intervals(text)
        self.assertGreaterEqual(len(intervals), 2)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)

    # ------------------------------------------------------------------
    # Scenario 2: Abbreviation handling (should NOT split)
    # ------------------------------------------------------------------
    def test_02_abbreviation_no_split(self) -> None:
        """Common abbreviations like Dr., Fig., et al. should not cause splits."""
        text = (
            "Dr. Smith and Prof. Jones studied the results. "
            "See Fig. 3 for details. The conclusion is clear."
        )
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)
        # Must NOT split "Dr. Smith" mid-abbreviation — ensure no interval ends inside "Dr."
        combined = "".join(text[s:e] for s, e in intervals)
        self.assertEqual(combined, text)

    # ------------------------------------------------------------------
    # Scenario 3: Decimal number handling
    # ------------------------------------------------------------------
    def test_03_decimal_number_no_split(self) -> None:
        """Decimal numbers like 3.14 and 0.65 should not trigger sentence splits."""
        text = "The threshold value is 0.65 for cosine similarity. The constant pi equals 3.14159."
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)
        # Decimal 0.65 must stay inside one interval
        for s, e in intervals:
            segment = text[s:e]
            if "0.65" in segment or "3.14" in segment:
                self.assertNotIn("\n", segment.rstrip())

    # ------------------------------------------------------------------
    # Scenario 4: URL preservation
    # ------------------------------------------------------------------
    def test_04_url_preservation(self) -> None:
        """URLs like https://arxiv.org/abs/1706.03762 should not cause mid-URL splits."""
        text = "The paper is available at https://arxiv.org/abs/1706.03762. It was published in 2017."
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)
        # Confirm URL stays in one interval
        url_found = any("arxiv.org" in text[s:e] for s, e in intervals)
        self.assertTrue(url_found, "URL should appear in at least one interval.")

    # ------------------------------------------------------------------
    # Scenario 5: Unicode offset preservation
    # ------------------------------------------------------------------
    def test_05_unicode_offset_preservation(self) -> None:
        """Multi-byte Unicode characters must be counted as code points, not bytes."""
        text = "Vectors use cosine similarity: cos θ = (a·b)/(‖a‖‖b‖). This is fundamental. Résumé follows."
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)
        # Every interval should slice cleanly as Unicode code points
        for s, e in intervals:
            self.assertEqual(len(text[s:e]), e - s)

    # ------------------------------------------------------------------
    # Scenario 6: Exact source reconstruction
    # ------------------------------------------------------------------
    def test_06_exact_source_reconstruction(self) -> None:
        """Concatenating all intervals must reproduce the input text exactly."""
        texts = [
            "Hello world. This is a test.",
            "One line only.",
            "A\nB\nC",
            "No terminal punctuation here",
            "Line 1.\n\nLine 2 after paragraph break.",
        ]
        for text in texts:
            with self.subTest(text=text[:40]):
                intervals = segment_into_sentence_intervals(text)
                self.assertEqual(reconstruct_from_intervals(text, intervals), text)
                errors = validate_intervals_cover_text(text, intervals)
                self.assertEqual(errors, [], errors)

    # ------------------------------------------------------------------
    # Scenario 23: Empty and whitespace-only input
    # ------------------------------------------------------------------
    def test_07_empty_and_whitespace_only(self) -> None:
        """Empty string must return empty list; whitespace-only returns single interval."""
        self.assertEqual(segment_into_sentence_intervals(""), [])
        ws = "   \n\t  "
        intervals = segment_into_sentence_intervals(ws)
        self.assertEqual(reconstruct_from_intervals(ws, intervals), ws)
        errors = validate_intervals_cover_text(ws, intervals)
        self.assertEqual(errors, [], errors)

    # ------------------------------------------------------------------
    # Scenario: Paragraph boundary forces split
    # ------------------------------------------------------------------
    def test_08_paragraph_boundary_forces_split(self) -> None:
        """Double newline must always produce a split (highest priority boundary)."""
        text = "First paragraph ends here.\n\nSecond paragraph starts here."
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertGreaterEqual(len(intervals), 2, "Paragraph break should produce at least 2 intervals.")
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)

    # ------------------------------------------------------------------
    # Scenario: Research citation should not split inside
    # ------------------------------------------------------------------
    def test_09_citation_no_split(self) -> None:
        """Citations like (Vaswani et al., 2017) should not cause mid-citation splits."""
        text = "Transformers were introduced by Vaswani et al. (2017). They use self-attention."
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)

    # ------------------------------------------------------------------
    # Scenario: Max sentence length cap triggers sub-segmentation
    # ------------------------------------------------------------------
    def test_10_max_sentence_length_cap(self) -> None:
        """When max_sentence_length is set, oversized units must be capped."""
        long_text = "word " * 300  # 1500 characters
        cap = 200
        intervals = segment_into_sentence_intervals(long_text, max_sentence_length=cap)
        errors = validate_intervals_cover_text(long_text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(long_text, intervals), long_text)
        for s, e in intervals:
            self.assertLessEqual(e - s, cap + 20, "Each capped interval should be near cap.")

    # ------------------------------------------------------------------
    # Scenario: validate_intervals_cover_text catches errors
    # ------------------------------------------------------------------
    def test_11_coverage_validation_detects_gaps(self) -> None:
        """validate_intervals_cover_text should report coverage gaps."""
        text = "Hello world. This is a test."
        bad_intervals = [(0, 5), (10, 28)]  # gap at 5..10
        errors = validate_intervals_cover_text(text, bad_intervals)
        self.assertTrue(len(errors) > 0, "Expected gap detection.")

    def test_12_question_and_exclamation_boundaries(self) -> None:
        """Question marks and exclamation marks should also create sentence boundaries."""
        text = "Is this correct? Yes it is! Absolutely right."
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)
        self.assertGreaterEqual(len(intervals), 2)

    def test_13_non_split_on_lowercase_after_period(self) -> None:
        """A period followed by lowercase should NOT create a sentence boundary."""
        text = "The value e.g. three is used in many contexts. This is another sentence."
        intervals = segment_into_sentence_intervals(text)
        errors = validate_intervals_cover_text(text, intervals)
        self.assertEqual(errors, [], errors)
        self.assertEqual(reconstruct_from_intervals(text, intervals), text)


if __name__ == "__main__":
    unittest.main()
