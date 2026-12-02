"""Golden 50-question evaluation dataset generator, verbatim verifier, and freeze guard."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from app.chunking.chunk_contracts import DEFAULT_DOCUMENT_MANIFEST_PATH
from app.ingestion.document_validator import _atomic_write_json
from app.preprocessing.pipeline_validator import (
    _resolve_inside_workspace,
    _resolve_workspace_root,
)
from app.preprocessing.text_preprocessor import DEFAULT_PREPROCESSED_PAGES_PATH

EVALUATION_DATASET_SCHEMA_VERSION = "1.0.0"
DEFAULT_EVAL_DIR = Path("data") / "evaluation"
DEFAULT_EVAL_DRAFT_PATH = DEFAULT_EVAL_DIR / "evaluation_dataset_draft.json"
DEFAULT_EVAL_FROZEN_PATH = DEFAULT_EVAL_DIR / "evaluation_dataset_frozen.json"

ALLOWED_CATEGORIES = frozenset(
    {"factual", "conceptual", "comparison", "multi_document", "unanswerable"}
)
ALLOWED_SPLITS = frozenset({"development", "held_out"})
ALLOWED_ANSWERABILITY = frozenset({"answerable", "unanswerable"})
ALLOWED_MANUAL_STATUSES = frozenset(
    {"PENDING_USER_REVIEW", "APPROVED", "NEEDS_EDIT", "REJECTED"}
)

REQUIRED_TOTAL_QUESTIONS = 50
REQUIRED_SPLIT_COUNTS = {"development": 20, "held_out": 30}
REQUIRED_CATEGORY_COUNTS = {
    "factual": 15,
    "conceptual": 10,
    "comparison": 10,
    "multi_document": 5,
    "unanswerable": 10,
}

# Smoke-test queries strictly excluded from the evaluation benchmark dataset.
EXCLUDED_SMOKE_TEST_QUERIES: tuple[str, ...] = (
    "What is scaled dot-product attention in transformers?",
    "What is Multi-Head Attention in transformers?",
    "Why is it beneficial compared to single attention?",
    "What quality aspects does RAGAS evaluate?",
    "What metrics does RAGAS evaluate for faithfulness?",
    "How is Sentence-BERT trained using siamese networks?",
    "How do bi-encoders improve dense passage retrieval compared to BM25?",
    "How does BM25 compare against dense passage retrieval?",
    "Why use bi-encoder architectures for dense passage retrieval?",
    "How does Reciprocal Rank Fusion combine search rankings?",
    "What was Apple quarterly iPhone revenue in Q4 2025?",
    "What accuracy did Sentence-BERT achieve on ImageNet object detection with YOLOv8?",
    "What does Attention Is All You Need conclude about quantum error correction codes on superconducting qubits?",
    "What ingredients are needed to bake a traditional French sourdough baguette?",
)

# Grounded corpus document metadata matching frozen manifests.
CORPUS_DOC_META: dict[str, tuple[str, str]] = {
    "doc_1706_03762v7_ef0e5369": ("Attention Is All You Need", "1706.03762v7.pdf"),
    "doc_1901_04085v5_e6393724": ("Passage Reranking with BERT", "1901.04085v5.pdf"),
    "doc_2005_11401v4_607a1497": ("Original RAG Research Paper", "2005.11401v4.pdf"),
    "doc_2020_emnlp_main_550_c0ef8f14": ("Dense Passage Retrieval", "2020.emnlp-main.550.pdf"),
    "doc_2024_eacl_demo_16_024b7ae0": ("RAGAS Evaluation", "2024.eacl-demo.16.pdf"),
    "doc_2312_10997v5_c9c2a47f": ("Advanced RAG Survey", "2312.10997v5.pdf"),
    "doc_cs224n_2019_notes01_wordvecs1_b003b31d": (
        "Stanford NLP Word Vectors",
        "cs224n-2019-notes01-wordvecs1.pdf",
    ),
    "doc_d19_1410_bcc46116": ("Sentence-BERT", "D19-1410.pdf"),
    "doc_machine_learning_glossary_ml_fun_8bcc4bf0": (
        "Google Machine Learning Glossary",
        "Machine Learning Glossary_ ML Fundamentals  _  Google for Developers.pdf",
    ),
    "doc_n19_1423_db5d97ad": ("BERT", "N19-1423.pdf"),
}


class EvaluationDatasetError(RuntimeError):
    """Raised when evaluation dataset generation, validation, or freezing fails."""


class DatasetAlreadyFrozenError(EvaluationDatasetError):
    """Raised when attempting to modify an already-frozen evaluation dataset."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_question_key(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"[^a-z0-9\s]", "", collapsed).strip()


def _src(doc_id: str, page_number: int, evidence_span: str) -> dict[str, Any]:
    title, filename = CORPUS_DOC_META[doc_id]
    return {
        "document_id": doc_id,
        "title": title,
        "filename": filename,
        "page_number": int(page_number),
        "evidence_span": evidence_span,
    }


def _q(
    qid: str,
    split: str,
    category: str,
    question: str,
    reference_answer: str,
    expected_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    answerability = "unanswerable" if category == "unanswerable" else "answerable"
    return {
        "question_id": qid,
        "split": split,
        "category": category,
        "answerability": answerability,
        "question": question,
        "reference_answer": reference_answer,
        "expected_sources": expected_sources,
        "manual_verification_status": "PENDING_USER_REVIEW",
        "reviewer_notes": "",
    }


def _build_50_candidate_questions() -> list[dict[str, Any]]:
    """Return the 50 original, smoke-excluded candidate questions grounded in corpus pages."""
    return [
        # --- FACTUAL: DEVELOPMENT (6) ---
        _q(
            "EVAL-001",
            "development",
            "factual",
            "How many identical layers compose the Transformer encoder stack, and what is the output dimension d_model across sub-layers?",
            "The Transformer encoder consists of N = 6 identical layers, and all sub-layers and embedding layers produce outputs of dimension d_model = 512.",
            [
                _src(
                    "doc_1706_03762v7_ef0e5369",
                    3,
                    "Encoder: The encoder is composed of a stack of N = 6 identical layers.",
                ),
                _src(
                    "doc_1706_03762v7_ef0e5369",
                    3,
                    "all sub-layers in the model, as well as the embedding\nlayers, produce outputs of dimension dmodel = 512.",
                ),
            ],
        ),
        _q(
            "EVAL-002",
            "development",
            "factual",
            "During BERT masked language model pre-training, what percentage of WordPiece tokens are masked at random and how are selected positions replaced?",
            "BERT masks 15% of all WordPiece tokens in each sequence at random. For each chosen token position, it is replaced with the [MASK] token 80% of the time, a random token 10% of the time, and kept unchanged 10% of the time.",
            [
                _src(
                    "doc_n19_1423_db5d97ad",
                    4,
                    "we mask 15% of all WordPiece to-\nkens in each sequence at random.",
                ),
                _src(
                    "doc_n19_1423_db5d97ad",
                    4,
                    "we replace\nthe i-th token with (1) the [MASK] token 80% of\nthe time (2) a random token 10% of the time (3)\nthe unchanged i-th token 10% of the time.",
                ),
            ],
        ),
        _q(
            "EVAL-003",
            "development",
            "factual",
            "In BERT passage re-ranking, what maximum lengths are enforced for the query alone and for the combined query, passage, and separator tokens?",
            "Queries are truncated to at most 64 tokens, and the concatenated sequence of query, passage, and separator tokens is truncated to a maximum length of 512 tokens.",
            [
                _src(
                    "doc_1901_04085v5_e6393724",
                    2,
                    "We truncate the query\nto have at most 64 tokens. We also truncate the passage text such that the concatenation of query,\npassage, and separator tokens have the maximum length of 512 tokens.",
                ),
            ],
        ),
        _q(
            "EVAL-004",
            "development",
            "factual",
            "How many disjoint 100-word Wikipedia passages were created from the December 20, 2018 Wikipedia dump in the DPR experimental setup?",
            "Preprocessing the December 20, 2018 English Wikipedia dump into disjoint 100-word text blocks produced 21,015,324 passages, each prepended with its Wikipedia article title and an [SEP] token.",
            [
                _src(
                    "doc_2020_emnlp_main_550_c0ef8f14",
                    4,
                    "We then split each article into multiple, disjoint text\nblocks of 100 words as passages, serving as our\nbasic retrieval units, following (Wang et al., 2019),\nwhich results in 21,015,324 passages in the end.",
                ),
            ],
        ),
        _q(
            "EVAL-005",
            "development",
            "factual",
            "According to the CS224n word vector lecture notes, which negative-sampling noise distribution exponent performs best?",
            "Raising the Unigram Model distribution to the power of 3/4 works best for negative sampling, increasing the probability that rare words are sampled relative to very frequent words.",
            [
                _src(
                    "doc_cs224n_2019_notes01_wordvecs1_b003b31d",
                    12,
                    "what seems to work best is\nthe Unigram Model raised to the power of 3/4.",
                ),
            ],
        ),
        _q(
            "EVAL-006",
            "development",
            "factual",
            "What regularization methods are listed in the Google Machine Learning Glossary to reduce overfitting?",
            "The Google Machine Learning Glossary lists L1 regularization, L2 regularization, dropout regularization, and early stopping (noted as not a formal regularization method, though effective at limiting overfitting).",
            [
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    78,
                    "regularization\nAny mechanism that reduces overfitting (#overfitting). Popular types of regularization\ninclude:\nL1 regularization (#L1_regularization)\nL2 regularization (#L2_regularization)\ndropout regularization (/machine-learning/glossary#dropout_regularization)\nearly stopping (#early_stopping)",
                ),
            ],
        ),
        # --- FACTUAL: HELD-OUT (9) ---
        _q(
            "EVAL-007",
            "held_out",
            "factual",
            "How many parallel attention heads does the base Transformer employ, and what dimensions d_k and d_v are used per head?",
            "The Transformer employs h = 8 parallel attention layers (heads), using d_k = d_v = d_model / h = 64 for each head.",
            [
                _src(
                    "doc_1706_03762v7_ef0e5369",
                    5,
                    "In this work we employ h = 8 parallel attention layers, or heads. For each of these we use\ndk = dv = dmodel/h = 64.",
                ),
            ],
        ),
        _q(
            "EVAL-008",
            "held_out",
            "factual",
            "What residual dropout rate P_drop and label smoothing value epsilon_ls were used to train the base Transformer model?",
            "The base Transformer used a dropout rate of P_drop = 0.1 and a label smoothing value of epsilon_ls = 0.1 during training.",
            [
                _src(
                    "doc_1706_03762v7_ef0e5369",
                    8,
                    "For the base model, we use a rate of\nPdrop = 0.1.\nLabel Smoothing During training, we employed label smoothing of value ϵls = 0.1 [36].",
                ),
            ],
        ),
        _q(
            "EVAL-009",
            "held_out",
            "factual",
            "What WordPiece vocabulary size does BERT use, and what special token starts every sequence?",
            "BERT uses WordPiece embeddings with a 30,000 token vocabulary, and the first token of every sequence is always the special classification token [CLS].",
            [
                _src(
                    "doc_n19_1423_db5d97ad",
                    4,
                    "We use WordPiece embeddings (Wu et al.,\n2016) with a 30,000 token vocabulary. The first\ntoken of every sequence is always a special clas-\nsification token ([CLS]).",
                ),
            ],
        ),
        _q(
            "EVAL-010",
            "held_out",
            "factual",
            "What are the three pooling strategies explored in Sentence-BERT, and which one is the default configuration?",
            "Sentence-BERT experiments with using the CLS-token output, computing the mean of all output vectors (MEAN-strategy), and computing max-over-time pooling (MAX-strategy), with MEAN as the default configuration.",
            [
                _src(
                    "doc_d19_1410_bcc46116",
                    3,
                    "computing the mean of all output vectors (MEAN-\nstrategy), and computing a max-over-time of the\noutput vectors (MAX-strategy). The default config-\nuration is MEAN.",
                ),
            ],
        ),
        _q(
            "EVAL-011",
            "held_out",
            "factual",
            "What distance metric and margin parameter epsilon are used in Sentence-BERT's Triplet Objective Function?",
            "In Sentence-BERT experiments, the triplet objective function uses Euclidean distance as the metric and sets the margin parameter epsilon = 1.",
            [
                _src(
                    "doc_d19_1410_bcc46116",
                    3,
                    "Margin ϵ ensures\nthat sp is at least ϵ closer to sa than sn. As metric\nwe use Euclidean distance and we set ϵ = 1 in our\nexperiments.",
                ),
            ],
        ),
        _q(
            "EVAL-012",
            "held_out",
            "factual",
            "During fine-tuning in the original RAG paper, which model components are updated and which encoder is kept fixed?",
            "RAG keeps the document encoder (BERT_d) and document index fixed to avoid costly periodic index rebuilds, fine-tuning only the query encoder (BERT_q) and the BART generator.",
            [
                _src(
                    "doc_2005_11401v4_607a1497",
                    4,
                    "We do not find this step necessary for strong performance, and keep the document encoder (and\nindex) fixed, only fine-tuning the query encoder BERTq and the BART generator.",
                ),
            ],
        ),
        _q(
            "EVAL-013",
            "held_out",
            "factual",
            "By what relative percentage in MRR@10 did BERT passage re-ranking outperform the previous state of the art on MS MARCO?",
            "The BERT passage re-ranker became the top entry on the MS MARCO passage retrieval leaderboard, outperforming the previous state of the art by 27% (relative) in MRR@10.",
            [
                _src(
                    "doc_1901_04085v5_e6393724",
                    1,
                    "outper-\nforming the previous state of the art by 27% (relative) in MRR@10.",
                ),
            ],
        ),
        _q(
            "EVAL-014",
            "held_out",
            "factual",
            "How was the WikiEval dataset constructed in the RAGAS evaluation paper?",
            "The RAGAS authors constructed WikiEval by selecting 50 Wikipedia pages covering events since the start of 2022 to collect question-context-answer triples annotated with human judgments.",
            [
                _src(
                    "doc_2024_eacl_demo_16_024b7ae0",
                    4,
                    "we created a new dataset,\nwhich we refer to as WikiEval4. To construct the\ndataset, we first selected 50 Wikipedia pages cov-\nering events that have happened since the start of\n20225.",
                ),
            ],
        ),
        _q(
            "EVAL-015",
            "held_out",
            "factual",
            "According to the Google Machine Learning Glossary, how does the Rectified Linear Unit (ReLU) activation function transform negative, zero, and positive inputs?",
            "If the input to ReLU is negative or zero, the output is 0; if the input is positive, the output equals the input.",
            [
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    76,
                    "Rectified Linear Unit (ReLU)\nAn activation function (#activation_function) with the following behavior:\nIf input is negative or zero, then the output is 0.\nIf input is positive, then the output is equal to the input.",
                ),
            ],
        ),
        # --- CONCEPTUAL: DEVELOPMENT (4) ---
        _q(
            "EVAL-016",
            "development",
            "conceptual",
            "Why must positional encodings be injected at the bottom of the Transformer encoder and decoder stacks?",
            "Because the Transformer contains no recurrence and no convolution, it has no built-in way to track sequence order, so positional encodings with dimension d_model are added to input embeddings to inject relative or absolute token position information.",
            [
                _src(
                    "doc_1706_03762v7_ef0e5369",
                    6,
                    "Since our model contains no recurrence and no convolution, in order for the model to make use of the\norder of the sequence, we must inject some information about the relative or absolute position of the\ntokens in the sequence. To this end, we add \"positional encodings\" to the input embeddings at the\nbottoms of the encoder and decoder stacks.",
                ),
            ],
        ),
        _q(
            "EVAL-017",
            "development",
            "conceptual",
            "Why cannot RAG-Sequence decoding be solved using a single standard beam search like RAG-Token?",
            "In RAG-Sequence, the sequence likelihood p(y|x) does not factorize into a standard per-token transition probability, so decoding runs separate beam searches for each retrieved document z and scores/marginalizes hypotheses across beams.",
            [
                _src(
                    "doc_2005_11401v4_607a1497",
                    4,
                    "RAG-Sequence For RAG-Sequence, the likelihood p(y|x) does not break into a conventional per-\ntoken likelihood, hence we cannot solve it with a single beam search. Instead, we run beam search for\neach document z, scoring each hypothesis using pθ(yi|x,z,y1:i−1).",
                ),
            ],
        ),
        _q(
            "EVAL-018",
            "development",
            "conceptual",
            "What are propositions in the DenseX approach described by the Advanced RAG survey, and why are they used as retrieval units?",
            "In DenseX, propositions are atomic expressions in text that each encapsulate a unique factual segment in a concise, self-contained natural language format to improve retrieval precision and relevance.",
            [
                _src(
                    "doc_2312_10997v5_c9c2a47f",
                    8,
                    "DenseX [30]proposed the concept of\nusing propositions as retrieval units. Propositions are defined\nas atomic expressions in the text, each encapsulating a unique\nfactual segment and presented in a concise, self-contained nat-\nural language format. This approach aims to enhance retrieval\nprecision and relevance.",
                ),
            ],
        ),
        _q(
            "EVAL-019",
            "development",
            "conceptual",
            "Why is accuracy considered a poor evaluation metric for classification models trained on class-imbalanced datasets?",
            "A model can achieve seemingly impressive high accuracy on a class-imbalanced dataset while having no real predictive power on the minority positive class; precision and recall are more informative metrics.",
            [
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    2,
                    "accuracy is usually a poor metric for evaluating classification models that process\nclass-imbalanced datasets",
                ),
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    3,
                    "Although 99.93% accuracy seems like a very impressive percentage, the model actually has no\npredictive power.\nPrecision (#precision) and recall (#recall) are usually more useful metrics than accuracy for\nevaluating models trained on class-imbalanced datasets.",
                ),
            ],
        ),
        # --- CONCEPTUAL: HELD-OUT (6) ---
        _q(
            "EVAL-020",
            "held_out",
            "conceptual",
            "Why does the sequential computation of recurrent models become critical at longer sequence lengths?",
            "Recurrent models generate hidden state h_t sequentially from h_{t-1} and input t, which precludes parallelization within training examples and becomes critical at long sequence lengths where memory limits cross-example batching.",
            [
                _src(
                    "doc_1706_03762v7_ef0e5369",
                    2,
                    "This inherently\nsequential nature precludes parallelization within training examples, which becomes critical at longer\nsequence lengths, as memory constraints limit batching across examples.",
                ),
            ],
        ),
        _q(
            "EVAL-021",
            "held_out",
            "conceptual",
            "How are input representations formed by summing embeddings before entering BERT?",
            "BERT's input embeddings are constructed as the sum of token embeddings, segmentation embeddings, and position embeddings.",
            [
                _src(
                    "doc_n19_1423_db5d97ad",
                    5,
                    "The input embeddings are the sum of the token embeddings, the segmenta-\ntion embeddings and the position embeddings.",
                ),
            ],
        ),
        _q(
            "EVAL-022",
            "held_out",
            "conceptual",
            "How does the in-batch negatives trick boost training efficiency for Dense Passage Retrieval?",
            "With B question-passage pairs in a mini-batch, computing S = Q P^T creates B x B similarity scores where every question gets paired with its positive passage plus B - 1 passages from the other batch items as negatives without extra passage encodings.",
            [
                _src(
                    "doc_2020_emnlp_main_550_c0ef8f14",
                    3,
                    "In-batch negatives Assume that we have B\nquestions in a mini-batch and each one is asso-\nciated with a relevant passage. Let Q and P be the\n(B×d) matrix of question and passage embeddings\nin a batch of size B. S = QPT is a (B×B) ma-\ntrix of similarity scores, where each row of which\ncorresponds to a question, paired with B passages.",
                ),
            ],
        ),
        _q(
            "EVAL-023",
            "held_out",
            "conceptual",
            "How does the RAGAS framework define and compute an answer's Faithfulness score without human reference answers?",
            "RAGAS defines an answer as faithful if its claims can be inferred from the context; an LLM decomposes the answer into statements S, verifies each statement s_i against context c(q), and computes F = |V| / |S| where |V| is the count of supported statements.",
            [
                _src(
                    "doc_2024_eacl_demo_16_024b7ae0",
                    3,
                    "Faithfulness We say that the answer as(q) is\nfaithful to the context c(q) if the claims that are\nmade in the answer can be inferred from the con-\ntext. To estimate faithfulness, we first use an LLM\nto extract a set of statements, S(as(q)).",
                ),
                _src(
                    "doc_2024_eacl_demo_16_024b7ae0",
                    3,
                    "The final faithfulness score, F , is then computed\nas F = |V | |S| , where |V | is the number of statements\nthat were supported according to the LLM and |S|\nis the total number of statements in S(as(q)).",
                ),
            ],
        ),
        _q(
            "EVAL-024",
            "held_out",
            "conceptual",
            "How does Self-RAG use reflection tokens to decide when to retrieve and evaluate generated segments?",
            "Self-RAG introduces two types of reflection tokens — retrieve and critic — allowing the model to autonomously decide when to trigger retrieval and score fragment-level beam-search candidates.",
            [
                _src(
                    "doc_2312_10997v5_c9c2a47f",
                    12,
                    "Self-RAG [25] introduces “reflection tokens” that allow\nthe model to introspect its outputs. These tokens come in\ntwo varieties: “retrieve” and “critic”. The model autonomously\ndecides when to activate retrieval, or alternatively, a predefined\nthreshold may trigger the process.",
                ),
            ],
        ),
        _q(
            "EVAL-025",
            "held_out",
            "conceptual",
            "What does the learning rate hyperparameter control during gradient descent training?",
            "Learning rate is a floating-point hyperparameter that controls how strongly gradient descent adjusts a model's weights and biases on each training iteration.",
            [
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    48,
                    "learning rate\nA floating-point number that tells the gradient descent (#gradient_descent) algorithm how\nstrongly to adjust weights and biases on each iteration (#iteration). For example, a learning rate\nof 0.3 would adjust weights and biases three times more powerfully than a learning rate of 0.1.",
                ),
            ],
        ),
        # --- COMPARISON: DEVELOPMENT (4) ---
        _q(
            "EVAL-026",
            "development",
            "comparison",
            "How do RAG-Sequence and RAG-Token differ in how retrieved documents condition generated output tokens?",
            "RAG-Sequence uses the same single retrieved document to generate the complete target sequence, whereas RAG-Token can marginalize over a different retrieved document to predict each individual target token.",
            [
                _src(
                    "doc_2005_11401v4_607a1497",
                    3,
                    "In one approach, RAG-Sequence, the model uses the same document\nto predict each target token. The second approach, RAG-Token, can predict each target token based\non a different document.",
                ),
            ],
        ),
        _q(
            "EVAL-027",
            "development",
            "comparison",
            "How do Naive RAG, Advanced RAG, and Modular RAG differ according to the Advanced RAG survey?",
            "Naive RAG follows a basic three-part indexing, retrieval, and generation chain; Advanced RAG retains a chain-like flow while adding pre-retrieval and post-retrieval optimizations; Modular RAG introduces swappable functional modules and supports flexible non-sequential flows.",
            [
                _src(
                    "doc_2312_10997v5_c9c2a47f",
                    4,
                    "(Left) Naive RAG mainly consists of three parts: indexing, retrieval and generation. (Middle)\nAdvanced RAG proposes multiple optimization strategies around pre-retrieval and post-retrieval, with a process similar to the Naive RAG, still following a\nchain-like structure. (Right) Modular RAG inherits and develops from the previous paradigm, showcasing greater flexibility overall.",
                ),
            ],
        ),
        _q(
            "EVAL-028",
            "development",
            "comparison",
            "How does finding the most similar sentence pair in 10,000 sentences compare in compute time between BERT cross-encoding and Sentence-BERT?",
            "Finding the closest pair among 10,000 sentences drops from roughly 65 hours with BERT cross-encoding to about 5 seconds for computing 10,000 Sentence-BERT embeddings plus ~0.01 seconds for cosine similarity.",
            [
                _src(
                    "doc_d19_1410_bcc46116",
                    2,
                    "most similar sentence pair in a collection of 10,000\nsentences is reduced from 65 hours with BERT to\nthe computation of 10,000 sentence embeddings\n(~5 seconds with SBERT) and computing cosine-\nsimilarity (~0.01 seconds).",
                ),
            ],
        ),
        _q(
            "EVAL-029",
            "development",
            "comparison",
            "How do the classification metrics precision and recall differ in the ground-truth vs. positive-prediction questions they answer?",
            "Precision measures what percentage of positive predictions were actually correct, whereas recall measures what percentage of true positive-class ground-truth examples the model correctly identified.",
            [
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    72,
                    "precision\nA metric for classification models (#classification_model) that answers the following\nquestion:\nWhen the model predicted the positive class (#positive_class), what percentage of the\npredictions were correct?",
                ),
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    75,
                    "When ground truth (#ground_truth) was the positive class (#positive_class), what percentage of\npredictions did the model correctly identify as the positive class?",
                ),
            ],
        ),
        # --- COMPARISON: HELD-OUT (6) ---
        _q(
            "EVAL-030",
            "held_out",
            "comparison",
            "What scalability drawback do SVD co-occurrence matrix methods have compared with neural word vector updates when vocabulary and corpus grow?",
            "In SVD co-occurrence methods, matrix dimensions change constantly as new words are added, SVD scales poorly to large matrices, and incorporating new words or documents is difficult.",
            [
                _src(
                    "doc_cs224n_2019_notes01_wordvecs1_b003b31d",
                    5,
                    "The dimensions of the matrix change very often (new words are\nadded very frequently and corpus changes in size). SVD based methods do not scale\nwell for big matrices and it is hard to\nincorporate new words or documents.",
                ),
            ],
        ),
        _q(
            "EVAL-031",
            "held_out",
            "comparison",
            "How did DPR with a FAISS in-memory index compare against BM25/Lucene in runtime query throughput and index-building cost?",
            "FAISS-indexed DPR processed 995.0 questions per second (top-100) compared to 23.7 questions per second per CPU thread for file-indexed BM25/Lucene, though building dense embeddings for 21 million passages took longer and required more resources.",
            [
                _src(
                    "doc_2020_emnlp_main_550_c0ef8f14",
                    7,
                    "DPR can be made incredibly efficient, processing\n995.0 questions per second, returning top 100 pas-\nsages per question. In contrast, BM25/Lucene (im-\nplemented in Java, using file index) processes 23.7\nquestions per second per CPU thread.\nOn the other hand, the time required for building\nan index for dense vectors is much longer.",
                ),
            ],
        ),
        _q(
            "EVAL-032",
            "held_out",
            "comparison",
            "How does BERT passage re-ranking's concatenated cross-attention design differ from DPR's decomposable dual-encoder similarity requirement?",
            "BERT passage re-ranking concatenates the query and passage into a single sequence up to 512 tokens and classifies the joint [CLS] vector, whereas DPR computes independent query and passage encodings via sim(q,p) = E_Q(q)^T E_P(p) because the similarity function must be decomposable to pre-compute passage vectors.",
            [
                _src(
                    "doc_1901_04085v5_e6393724",
                    2,
                    "concatenation of query,\npassage, and separator tokens have the maximum length of 512 tokens. We use a BERTLARGE model\nas a binary classification model, that is, we use the [CLS] vector as input to a single layer neural\nnetwork to obtain the probability of the passage being relevant.",
                ),
                _src(
                    "doc_2020_emnlp_main_550_c0ef8f14",
                    3,
                    "the similarity function\nneeds to be decomposable so that the represen-\ntations of the collection of passages can be pre-\ncomputed.",
                ),
            ],
        ),
        _q(
            "EVAL-033",
            "held_out",
            "comparison",
            "On the seven STS datasets in Table 1 of Sentence-BERT, how did average SBERT-NLI-base correlation compare against averaged BERT embeddings and BERT CLS-vector?",
            "SBERT-NLI-base achieved an average STS correlation of 74.89, outperforming averaged BERT embeddings (54.81) and the BERT CLS-vector (29.19).",
            [
                _src(
                    "doc_d19_1410_bcc46116",
                    4,
                    "Avg. BERT embeddings 38.78 57.98 57.98 63.15 61.06 46.35 58.40 54.81\nBERT CLS-vector 20.16 30.01 20.09 36.88 38.08 16.50 42.63 29.19",
                ),
                _src(
                    "doc_d19_1410_bcc46116",
                    4,
                    "SBERT-NLI-base 70.97 76.53 73.19 79.09 74.30 77.03 72.91 74.89",
                ),
            ],
        ),
        _q(
            "EVAL-034",
            "held_out",
            "comparison",
            "How do iterative retrieval, recursive retrieval, and adaptive retrieval differ in Advanced RAG augmentation flows?",
            "Iterative retrieval alternates between retrieval and generation across steps; recursive retrieval iteratively refines the query and decomposes problems into sub-problems; adaptive retrieval lets the RAG system autonomously decide whether retrieval is needed and when to stop.",
            [
                _src(
                    "doc_2312_10997v5_c9c2a47f",
                    11,
                    "Iterative retrieval involves\nalternating between retrieval and generation, allowing for richer and more targeted context from the knowledge base at each step. (Middle) Recursive retrieval\ninvolves gradually refining the user query and breaking down the problem into sub-problems, then continuously solving complex problems through retrieval\nand generation. (Right) Adaptive retrieval focuses on enabling the RAG system to autonomously determine whether external knowledge retrieval is necessary\nand when to stop retrieval and generation",
                ),
            ],
        ),
        _q(
            "EVAL-035",
            "held_out",
            "comparison",
            "How does the Google Machine Learning Glossary distinguish a regression model from a classification model?",
            "A regression model outputs a numerical prediction (such as house price or rainfall amount), whereas a classification model generates a class prediction—even if classes happen to have numeric names like postal codes.",
            [
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    77,
                    "regression model\nInformally, a model that generates a numerical prediction. (In contrast, a classification\nmodel (#classification_model) generates a class prediction.)",
                ),
                _src(
                    "doc_machine_learning_glossary_ml_fun_8bcc4bf0",
                    78,
                    "a model that predicts a numeric postal code is a classification model, not\na regression model.",
                ),
            ],
        ),
        # --- MULTI-DOCUMENT: DEVELOPMENT (2) ---
        _q(
            "EVAL-036",
            "development",
            "multi_document",
            "How does BERT adapt the Transformer encoder design while replacing left-to-right language modeling with bidirectional pre-training?",
            "The Transformer paper introduced stacked self-attention encoder layers (N = 6) with residual connections and feed-forward sub-layers; BERT builds on deep bidirectional Transformer pre-training by using a masked language model (MLM) objective instead of unidirectional left-to-right pre-training so representations fuse both left and right context.",
            [
                _src(
                    "doc_1706_03762v7_ef0e5369",
                    3,
                    "Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two\nsub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-\nwise fully connected feed-forward network.",
                ),
                _src(
                    "doc_n19_1423_db5d97ad",
                    2,
                    "Unlike left-to-\nright language model pre-training, the MLM ob-\njective enables the representation to fuse the left\nand the right context, which allows us to pre-\ntrain a deep bidirectional Transformer.",
                ),
            ],
        ),
        _q(
            "EVAL-037",
            "development",
            "multi_document",
            "Why does the Advanced RAG survey advocate post-retrieval reranking, and how does BERT implement passage reranking with a classification layer?",
            "The Advanced RAG survey notes that naive concatenation of too many documents introduces noise, and reranking reorders chunks to place the most pertinent results first while filtering the context pool; Nogueira & Cho implement this by passing query+passage through BERT_LARGE and projecting the [CLS] vector through a single neural layer to score passage relevance.",
            [
                _src(
                    "doc_2312_10997v5_c9c2a47f",
                    10,
                    "Reranking fundamentally reorders document\nchunks to highlight the most pertinent results first, effectively\nreducing the overall document pool",
                ),
                _src(
                    "doc_1901_04085v5_e6393724",
                    2,
                    "We use a BERTLARGE model\nas a binary classification model, that is, we use the [CLS] vector as input to a single layer neural\nnetwork to obtain the probability of the passage being relevant.",
                ),
            ],
        ),
        # --- MULTI-DOCUMENT: HELD-OUT (3) ---
        _q(
            "EVAL-038",
            "held_out",
            "multi_document",
            "How does the original RAG model use Maximum Inner Product Search over a non-parametric index, and what inner-product similarity function does DPR define for query-passage retrieval?",
            "The original RAG architecture retrieves top-K documents from a non-parametric document index using Maximum Inner Product Search (MIPS) conditioned on a query encoder q(x) before seq2seq generation; Dense Passage Retrieval formalizes dense similarity as the dot product sim(q, p) = E_Q(q)^T E_P(p) between separately encoded question and passage vectors.",
            [
                _src(
                    "doc_2005_11401v4_607a1497",
                    2,
                    "For query x, we use\nMaximum Inner Product Search (MIPS) to find the top-K documents zi.",
                ),
                _src(
                    "doc_2020_emnlp_main_550_c0ef8f14",
                    3,
                    "We define\nthe similarity between the question and the passage\nusing the dot product of their vectors:\nsim(q,p) = EQ(q)⊺EP (p).",
                ),
            ],
        ),
        _q(
            "EVAL-039",
            "held_out",
            "multi_document",
            "Which core evaluation dimensions appear in Table III of the Advanced RAG Survey and are formalized as reference-free LLM metrics in RAGAS?",
            "Both works emphasize Faithfulness and Context Relevance: the Advanced RAG survey includes Faithfulness, Context Relevance, and Answer Relevance in its RAG evaluation summary (Table III), while RAGAS formalizes reference-free faithfulness as supported-statement ratio F = |V|/|S| and context relevance CR to penalize redundant retrieved sentences.",
            [
                _src(
                    "doc_2312_10997v5_c9c2a47f",
                    14,
                    "Relevance Faithfulness Answer Relevance Noise Robustness Negative Rejection",
                ),
                _src(
                    "doc_2024_eacl_demo_16_024b7ae0",
                    3,
                    "First, Faithfulness refers to the idea that the\nanswer should be grounded in the given context.",
                ),
                _src(
                    "doc_2024_eacl_demo_16_024b7ae0",
                    4,
                    "Context relevance The context c(q) is consid-\nered relevant to the extent that it exclusively con-\ntains information that is needed to answer the ques-\ntion. In particular, this metric aims to penalise the\ninclusion of redundant information.",
                ),
            ],
        ),
        _q(
            "EVAL-040",
            "held_out",
            "multi_document",
            "Why do both Sentence-BERT and Dense Passage Retrieval adopt bi-encoder/siamese representations instead of multi-layer cross-attention for large-scale similarity or passage indexing?",
            "Sentence-BERT explains that computing pairwise BERT cross-attention or poly-encoder attention across n items entails O(n^2) score computations (e.g., 65 hours for 10,000 sentences), whereas pooled siamese embeddings allow fast cosine comparison; similarly, DPR requires a decomposable dot-product similarity so millions of passage vectors can be pre-computed offline.",
            [
                _src(
                    "doc_d19_1410_bcc46116",
                    3,
                    "However, poly-\nencoders have the drawback that the score function\nis not symmetric and the computational overhead\nis too large for use-cases like clustering, which\nwould require O(n2) score computations.",
                ),
                _src(
                    "doc_2020_emnlp_main_550_c0ef8f14",
                    3,
                    "networks consisting of multiple\nlayers of cross attentions, the similarity function\nneeds to be decomposable so that the represen-\ntations of the collection of passages can be pre-\ncomputed.",
                ),
            ],
        ),
        # --- UNANSWERABLE: DEVELOPMENT (4) ---
        _q(
            "EVAL-041",
            "development",
            "unanswerable",
            "What learning rate schedule and parameter count did OpenAI report for GPT-4o in the corpus?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-042",
            "development",
            "unanswerable",
            "What HNSW m and ef_construct index settings does Attention Is All You Need recommend for Qdrant collections?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-043",
            "development",
            "unanswerable",
            "What quarterly cloud infrastructure revenue did Alphabet report for Q1 2026?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-044",
            "development",
            "unanswerable",
            "Which Kubernetes Helm chart version does the Sentence-BERT paper specify for production deployment?",
            "This information is not present in the provided corpus.",
            [],
        ),
        # --- UNANSWERABLE: HELD-OUT (6) ---
        _q(
            "EVAL-045",
            "held_out",
            "unanswerable",
            "What BLEU score did the Transformer achieve on the WMT 2024 English-to-Japanese translation test set?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-046",
            "held_out",
            "unanswerable",
            "According to the Dense Passage Retrieval paper, what is the query latency of PostgreSQL pgvector with 16 million rows?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-047",
            "held_out",
            "unanswerable",
            "What ambient fermentation temperature does the Advanced RAG Survey specify for baking rye bread?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-048",
            "held_out",
            "unanswerable",
            "What MMLU accuracy score did LLaMA-3 70B achieve in Table 1 of the BERT NAACL 2019 paper?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-049",
            "held_out",
            "unanswerable",
            "How many cardiology patients were enrolled in the clinical trial evaluated in the RAGAS paper?",
            "This information is not present in the provided corpus.",
            [],
        ),
        _q(
            "EVAL-050",
            "held_out",
            "unanswerable",
            "What interest rate cut did the European Central Bank announce in October 2025?",
            "This information is not present in the provided corpus.",
            [],
        ),
    ]


def _load_preprocessed_pages_map(preprocessed_pages_path: Path) -> dict[tuple[str, int], str]:
    pages_map: dict[tuple[str, int], str] = {}
    with preprocessed_pages_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            did = rec["document_id"]
            page_num = int(rec.get("physical_page_number") or rec.get("page_number"))
            pages_map[(did, page_num)] = str(rec.get("cleaned_text", ""))
    return pages_map


def _compute_verification_summary(questions: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(q.get("manual_verification_status", "PENDING_USER_REVIEW") for q in questions)
    split_counts = Counter(q.get("split") for q in questions)
    cat_counts = Counter(q.get("category") for q in questions)
    all_approved = len(questions) == REQUIRED_TOTAL_QUESTIONS and counts.get("APPROVED", 0) == REQUIRED_TOTAL_QUESTIONS
    return {
        "total_questions": len(questions),
        "split_counts": dict(sorted(split_counts.items())),
        "category_counts": dict(sorted(cat_counts.items())),
        "approved_count": counts.get("APPROVED", 0),
        "needs_edit_count": counts.get("NEEDS_EDIT", 0),
        "rejected_count": counts.get("REJECTED", 0),
        "pending_count": counts.get("PENDING_USER_REVIEW", 0),
        "ready_to_freeze": all_approved,
    }


def verify_dataset_integrity(
    dataset: dict[str, Any],
    *,
    workspace_root: Path | None = None,
    preprocessed_pages_path: Path | None = None,
    require_all_approved: bool = False,
) -> dict[str, Any]:
    """Verify 50-question structure, splits, smoke-query exclusion, and verbatim evidence spans."""
    root = _resolve_workspace_root(workspace_root)
    questions = dataset.get("questions")
    if not isinstance(questions, list):
        raise EvaluationDatasetError("Dataset 'questions' field must be a list.")

    if len(questions) != REQUIRED_TOTAL_QUESTIONS:
        raise EvaluationDatasetError(
            f"Expected {REQUIRED_TOTAL_QUESTIONS} evaluation questions, found {len(questions)}."
        )

    split_counts = Counter()
    cat_counts = Counter()
    seen_ids: set[str] = set()
    seen_q_norms: set[str] = set()
    excluded_norms = {_normalize_question_key(q) for q in EXCLUDED_SMOKE_TEST_QUERIES}

    prep_path = (
        preprocessed_pages_path
        if preprocessed_pages_path is not None
        else (root / DEFAULT_PREPROCESSED_PAGES_PATH)
    )
    pages_map = _load_preprocessed_pages_map(prep_path) if prep_path.is_file() else None

    for item in questions:
        qid = str(item.get("question_id", "")).strip()
        if not qid or qid in seen_ids:
            raise EvaluationDatasetError(f"Duplicate or missing question_id: {qid!r}.")
        seen_ids.add(qid)

        split = item.get("split")
        if split not in ALLOWED_SPLITS:
            raise EvaluationDatasetError(f"{qid}: invalid split {split!r}.")
        split_counts[split] += 1

        cat = item.get("category")
        if cat not in ALLOWED_CATEGORIES:
            raise EvaluationDatasetError(f"{qid}: invalid category {cat!r}.")
        cat_counts[cat] += 1

        q_text = str(item.get("question", "")).strip()
        if len(q_text) < 12:
            raise EvaluationDatasetError(f"{qid}: question text is too short or empty.")
        q_norm = _normalize_question_key(q_text)
        if q_norm in seen_q_norms:
            raise EvaluationDatasetError(f"{qid}: duplicate question text detected.")
        if q_norm in excluded_norms:
            raise EvaluationDatasetError(
                f"{qid}: question overlaps with an excluded smoke-test query."
            )
        seen_q_norms.add(q_norm)

        ans_label = item.get("answerability")
        if ans_label not in ALLOWED_ANSWERABILITY:
            raise EvaluationDatasetError(f"{qid}: invalid answerability {ans_label!r}.")

        ref_ans = str(item.get("reference_answer", "")).strip()
        if not ref_ans:
            raise EvaluationDatasetError(f"{qid}: reference_answer must be non-empty.")

        status = item.get("manual_verification_status")
        if status not in ALLOWED_MANUAL_STATUSES:
            raise EvaluationDatasetError(
                f"{qid}: invalid manual_verification_status {status!r}."
            )
        if require_all_approved and status != "APPROVED":
            raise EvaluationDatasetError(
                f"Cannot approve/freeze dataset: {qid} has manual_verification_status={status!r}."
            )

        sources = item.get("expected_sources")
        if not isinstance(sources, list):
            raise EvaluationDatasetError(f"{qid}: expected_sources must be a list.")

        if cat == "unanswerable":
            if ans_label != "unanswerable" or sources:
                raise EvaluationDatasetError(
                    f"{qid}: unanswerable item must have answerability='unanswerable' and expected_sources=[]."
                )
        else:
            if ans_label != "answerable" or not sources:
                raise EvaluationDatasetError(
                    f"{qid}: answerable item must have answerability='answerable' and non-empty expected_sources."
                )
            doc_ids_for_item = {s.get("document_id") for s in sources}
            if cat == "multi_document" and len(doc_ids_for_item) < 2:
                raise EvaluationDatasetError(
                    f"{qid}: multi_document question must cite at least 2 distinct documents."
                )
            for s in sources:
                did = s.get("document_id")
                pnum = s.get("page_number")
                span = str(s.get("evidence_span", ""))
                if not did or not isinstance(pnum, int) or pnum < 1 or not span.strip():
                    raise EvaluationDatasetError(
                        f"{qid}: malformed source record {s!r}."
                    )
                if pages_map is not None:
                    page_text = pages_map.get((did, pnum))
                    if page_text is None:
                        raise EvaluationDatasetError(
                            f"{qid}: source ({did}, p.{pnum}) not found in preprocessed_pages.jsonl."
                        )
                    if span not in page_text:
                        raise EvaluationDatasetError(
                            f"{qid}: evidence_span not found verbatim on ({did}, p.{pnum}): {span[:120]!r}"
                        )

    if dict(split_counts) != REQUIRED_SPLIT_COUNTS:
        raise EvaluationDatasetError(
            f"Split counts {dict(split_counts)} do not match required {REQUIRED_SPLIT_COUNTS}."
        )
    if dict(cat_counts) != REQUIRED_CATEGORY_COUNTS:
        raise EvaluationDatasetError(
            f"Category counts {dict(cat_counts)} do not match required {REQUIRED_CATEGORY_COUNTS}."
        )

    return _compute_verification_summary(questions)


def build_draft_evaluation_dataset(
    *,
    workspace_root: Path | None = None,
    output_path: Path | None = None,
    preprocessed_pages_path: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Create the initial unfrozen 50-question draft awaiting manual review."""
    root = _resolve_workspace_root(workspace_root)
    frozen_p = root / DEFAULT_EVAL_FROZEN_PATH
    if frozen_p.is_file():
        raise DatasetAlreadyFrozenError(
            "An approved frozen evaluation dataset already exists; refusing to overwrite."
        )

    target = _resolve_inside_workspace(
        output_path if output_path is not None else DEFAULT_EVAL_DRAFT_PATH,
        root,
        label="draft evaluation dataset",
    )
    if target.exists() and not overwrite:
        raise EvaluationDatasetError(
            f"Draft dataset already exists at {target.name}; pass overwrite=True to regenerate."
        )

    questions = _build_50_candidate_questions()
    doc_manifest_p = root / DEFAULT_DOCUMENT_MANIFEST_PATH
    payload: dict[str, Any] = {
        "schema_version": EVALUATION_DATASET_SCHEMA_VERSION,
        "dataset_id": "DOCUMIND_EVAL_V1",
        "created_at_utc": _utc_now_iso(),
        "updated_at_utc": _utc_now_iso(),
        "frozen": False,
        "frozen_at_utc": None,
        "dataset_sha256": None,
        "verification_status": "PENDING_MANUAL_REVIEW",
        "source_corpus_manifest_present": doc_manifest_p.is_file(),
        "excluded_smoke_queries_count": len(EXCLUDED_SMOKE_TEST_QUERIES),
        "questions": questions,
    }
    summary = verify_dataset_integrity(
        payload,
        workspace_root=root,
        preprocessed_pages_path=preprocessed_pages_path,
        require_all_approved=False,
    )
    payload["verification_summary"] = summary
    _atomic_write_json(payload, target)
    return target


def load_evaluation_dataset(
    *,
    workspace_root: Path | None = None,
    prefer_frozen: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Load the frozen dataset if present (when prefer_frozen=True), otherwise the draft."""
    root = _resolve_workspace_root(workspace_root)
    frozen_p = root / DEFAULT_EVAL_FROZEN_PATH
    draft_p = root / DEFAULT_EVAL_DRAFT_PATH
    if prefer_frozen and frozen_p.is_file():
        return json.loads(frozen_p.read_text(encoding="utf-8")), frozen_p
    if draft_p.is_file():
        return json.loads(draft_p.read_text(encoding="utf-8")), draft_p
    raise EvaluationDatasetError(
        "No evaluation dataset found. Generate the draft first via `python -m app.evaluation.dataset --build-draft`."
    )


def update_question_review_status(
    *,
    question_id: str,
    manual_verification_status: str,
    reviewer_notes: str = "",
    edited_question: str | None = None,
    edited_reference_answer: str | None = None,
    freeze_if_all_approved: bool = False,
    workspace_root: Path | None = None,
    preprocessed_pages_path: Path | None = None,
) -> dict[str, Any]:
    """Record a manual review decision for a draft question and optionally freeze when all 50 pass."""
    root = _resolve_workspace_root(workspace_root)
    frozen_p = root / DEFAULT_EVAL_FROZEN_PATH
    if frozen_p.is_file():
        raise DatasetAlreadyFrozenError(
            "Evaluation dataset is already frozen and locked; review mutations are disabled."
        )
    if manual_verification_status not in ALLOWED_MANUAL_STATUSES:
        raise EvaluationDatasetError(
            f"Invalid manual_verification_status: {manual_verification_status!r}."
        )

    draft_p = _resolve_inside_workspace(DEFAULT_EVAL_DRAFT_PATH, root, label="draft dataset")
    if not draft_p.is_file():
        raise EvaluationDatasetError("Draft evaluation dataset does not exist yet.")

    payload = json.loads(draft_p.read_text(encoding="utf-8"))
    matched = None
    for q in payload.get("questions", []):
        if q.get("question_id") == question_id:
            matched = q
            break
    if matched is None:
        raise EvaluationDatasetError(f"Question ID {question_id!r} not found in draft dataset.")

    if edited_question is not None and edited_question.strip():
        matched["question"] = edited_question.strip()
    if edited_reference_answer is not None and edited_reference_answer.strip():
        matched["reference_answer"] = edited_reference_answer.strip()
    matched["manual_verification_status"] = manual_verification_status
    matched["reviewer_notes"] = reviewer_notes.strip()
    matched["reviewed_at_utc"] = _utc_now_iso()

    summary = verify_dataset_integrity(
        payload,
        workspace_root=root,
        preprocessed_pages_path=preprocessed_pages_path,
        require_all_approved=False,
    )
    payload["updated_at_utc"] = _utc_now_iso()
    payload["verification_summary"] = summary
    payload["verification_status"] = (
        "READY_TO_FREEZE" if summary["ready_to_freeze"] else "PENDING_MANUAL_REVIEW"
    )
    _atomic_write_json(payload, draft_p)

    frozen_path_str: str | None = None
    if freeze_if_all_approved and summary["ready_to_freeze"]:
        frozen_path = freeze_evaluation_dataset(
            workspace_root=root, preprocessed_pages_path=preprocessed_pages_path
        )
        frozen_path_str = str(frozen_path.relative_to(root).as_posix())

    return {
        "question_id": question_id,
        "manual_verification_status": manual_verification_status,
        "verification_summary": summary,
        "frozen": bool(frozen_path_str),
        "frozen_path": frozen_path_str,
    }


def _canonical_questions_sha256(questions: list[dict[str, Any]]) -> str:
    canonical = json.dumps(questions, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def freeze_evaluation_dataset(
    *,
    workspace_root: Path | None = None,
    preprocessed_pages_path: Path | None = None,
) -> Path:
    """Freeze the reviewed evaluation dataset ONLY when all 50 questions are manually APPROVED."""
    root = _resolve_workspace_root(workspace_root)
    draft_p = _resolve_inside_workspace(DEFAULT_EVAL_DRAFT_PATH, root, label="draft dataset")
    frozen_p = _resolve_inside_workspace(DEFAULT_EVAL_FROZEN_PATH, root, label="frozen dataset")
    if frozen_p.is_file():
        raise DatasetAlreadyFrozenError(
            "Frozen evaluation dataset already exists; refusing to re-freeze or mutate."
        )
    if not draft_p.is_file():
        raise EvaluationDatasetError("Cannot freeze: draft evaluation dataset does not exist.")

    draft = json.loads(draft_p.read_text(encoding="utf-8"))
    summary = verify_dataset_integrity(
        draft,
        workspace_root=root,
        preprocessed_pages_path=preprocessed_pages_path,
        require_all_approved=True,
    )

    frozen_payload = dict(draft)
    frozen_payload["frozen"] = True
    frozen_payload["frozen_at_utc"] = _utc_now_iso()
    frozen_payload["verification_status"] = "APPROVED_AND_FROZEN"
    frozen_payload["verification_summary"] = summary
    frozen_payload["dataset_sha256"] = _canonical_questions_sha256(frozen_payload["questions"])
    _atomic_write_json(frozen_payload, frozen_p)
    return frozen_p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage the DocuMind AI 50-question evaluation dataset.")
    parser.add_argument("--build-draft", action="store_true", help="Write draft evaluation dataset.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing unfrozen draft.")
    parser.add_argument("--verify", action="store_true", help="Verify dataset integrity & verbatim spans.")
    parser.add_argument("--review-id", help="Question ID to mark during manual CLI review.")
    parser.add_argument(
        "--status",
        choices=sorted(ALLOWED_MANUAL_STATUSES),
        help="Verification status to assign to --review-id.",
    )
    parser.add_argument("--notes", default="", help="Reviewer notes for --review-id.")
    parser.add_argument("--freeze", action="store_true", help="Freeze draft once 50/50 are APPROVED.")
    args = parser.parse_args(argv)

    if args.build_draft:
        path = build_draft_evaluation_dataset(overwrite=args.overwrite)
        print(f"Draft written: {path}")

    if args.review_id:
        if not args.status:
            parser.error("--review-id requires --status.")
        res = update_question_review_status(
            question_id=args.review_id,
            manual_verification_status=args.status,
            reviewer_notes=args.notes,
        )
        print(json.dumps(res, indent=2))

    if args.verify:
        ds, p = load_evaluation_dataset()
        summary = verify_dataset_integrity(ds, require_all_approved=bool(ds.get("frozen")))
        print(json.dumps({"path": str(p), "frozen": ds.get("frozen"), "summary": summary}, indent=2))

    if args.freeze:
        frozen_p = freeze_evaluation_dataset()
        print(f"Dataset approved and frozen: {frozen_p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
