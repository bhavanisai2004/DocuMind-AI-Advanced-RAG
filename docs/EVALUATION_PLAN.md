# DocuMind AI — Evaluation Plan (Planning Only)

> **Status Notice:** This is a **planning specification only**. No evaluation questions have been authored and no experiments have been executed as of **M00-D**. Benchmark results will only be recorded after **M11–M13** are authorized and executed.

---

## 1. Planned Golden Evaluation Dataset (`50` Manually Reviewed Questions)

In **M11**, we will construct and freeze a `50`-question golden evaluation dataset derived strictly from the 10-document knowledge base (`data/raw/`), with zero overlap between tuning and final testing:

### Dataset Split
| Subset | Question Count | Purpose |
| :--- | ---: | :--- |
| **Development Set** | **20** | Used during **M12** to compare experiments (`EXP-01`–`EXP-07`), tune parameters, and choose the winning pipeline configuration. |
| **Held-Out Test Set** | **30** | Strictly locked away during tuning; evaluated **once** in **M13** on the chosen configuration to measure unbiased real-world performance. |
| **Total Golden Dataset** | **50** | Manually reviewed and frozen prior to optimization. |

### Question Category Distribution (`50` Total)
| Question Type | Count | What It Tests |
| :--- | ---: | :--- |
| **Factual** | **15** | Direct lookup of specific facts, formulas, dates, hyper-parameters, or definitions stated in a single paper/glossary entry. |
| **Conceptual** | **10** | Explaining *how* or *why* a mechanism works (e.g., scaled dot-product attention, Siamese BERT pooling, or RAGAS faithfulness). |
| **Comparison** | **10** | Contrasting two methods, architectures, or retrieval strategies (e.g., dense vs. sparse retrieval, or cross-encoder vs. bi-encoder). |
| **Multi-document** | **5** | Synthesizing evidence spanning two or more documents in the 10-PDF corpus. |
| **Unanswerable** | **10** | Plausible questions whose answers are **not** present in the 10 PDFs, testing whether the system refuses to hallucinate (abstention). |
| **Total** | **50** | Balanced coverage across simple lookups, reasoning, synthesis, and safe refusal. |

*(Both the `20` development and `30` held-out splits will preserve proportional category representation when authored in M11.)*

---

## 2. Seven Proposed Retrieval Optimization Experiments (`EXP-01`–`EXP-07`)

Each experiment isolates a clear retrieval/chunking design choice so we can measure what actually improves performance:

| Experiment ID | Configuration Description | Primary Hypothesis Tested |
| :--- | :--- | :--- |
| **EXP-01** | **Fixed-size chunking without overlap** (dense retrieval baseline) | Establishes baseline retrieval performance; checks whether hard character/token cuts hurt boundary recall. |
| **EXP-02** | **Fixed-size chunking with overlap** (dense retrieval) | Tests whether sliding-window overlap prevents concepts split at chunk borders from losing context. |
| **EXP-03** | **Recursive chunking** (dense retrieval) | Tests whether splitting along paragraphs, headings, and sentences preserves semantic coherence better than fixed cuts. |
| **EXP-04** | **Semantic chunking** (dense retrieval using embedding boundaries) | Tests whether grouping adjacent sentences by embedding similarity yields cleaner topical chunks. |
| **EXP-05** | **Dense retrieval with cross-encoder reranking** | Tests whether joint `(query, chunk)` reranking over a larger candidate pool improves top-k precision (`Hit@1/@3`, `MRR`) over dense search alone. |
| **EXP-06** | **Hybrid dense and BM25 retrieval** | Tests whether fusing dense semantic search with BM25 keyword matching captures exact terms/acronyms missed by embeddings alone. |
| **EXP-07** | **Hybrid retrieval with cross-encoder reranking** | Tests the full optimized stack: broad semantic + BM25 recall followed by high-precision cross-encoder reranking. |

---

## 3. Evaluation Metrics (Explained in Simple English)

### Retrieval Metrics (Did we find the right source passages?)
1. **Hit Rate@1, @3, and @5:** Out of all answerable questions, what percentage of the time does at least one correct ground-truth passage appear inside the top `1`, top `3`, or top `5` retrieved chunks?
2. **Recall@K:** Out of *all* relevant evidence passages needed to answer a question (especially important for multi-document questions), what fraction was successfully retrieved in the top `K` results?
3. **Precision@K:** Out of the `K` chunks we retrieved and sent forward, what fraction is actually relevant? Higher precision means less noise in the LLM's context window.
4. **Mean Reciprocal Rank (MRR):** Measures how *high up* the first correct chunk appears in the ranked list (`1 / rank` averaged across questions). A correct chunk at rank #1 scores `1.0`; at rank #2 scores `0.5`; at rank #5 scores `0.2`.

### End-to-End Answer & Guardrail Metrics (Did the LLM give an accurate, honest answer?)
5. **Answer Correctness:** How factually accurate and complete the generated answer is compared to the manually verified reference answer.
6. **Answer Relevance:** How directly the generated response addresses what the user actually asked without drifting off-topic.
7. **Faithfulness:** Whether every factual claim in the generated answer is strictly supported by the retrieved context chunks (no outside guessing or hallucinations).
8. **Citation Accuracy:** Whether the cited document IDs and page numbers actually exist in the retrieved context and genuinely support the attached statements.
9. **Abstention Accuracy:** On the `10` unanswerable questions (and overall), how accurately the system refuses to fabricate an answer when supporting evidence is missing, while not over-refusing answerable questions.

### System Efficiency Metrics (Is it fast enough on our desktop + API setup?)
10. **Retrieval Latency:** Time (in milliseconds/seconds) from receiving a user question to producing the final ranked top-k chunks (covering query embedding, vector/BM25 search, fusion, and optional reranking).
11. **End-to-End Latency:** Total wall-clock time from receiving the user question to returning the final cited answer (retrieval + LLM generation + citation validation).

---

## 4. Mandatory Evaluation Rules
1. **Manual Evidence Verification:** Manually verify all expected answers and supporting source evidence against the raw PDFs before running automated metrics.
2. **Strict Ground-Truth Provenance:** Record `document_id`, `page_number`, and exact verbatim `evidence_span` for every answerable question (and explicit non-coverage notes for unanswerable items).
3. **Dataset Freeze Before Optimization:** Lock and checksum the 50-question dataset in `data/evaluation/` before running `EXP-01`–`EXP-07`.
4. **Development Set for Tuning:** Use only the `20` development questions to compare chunkers, `top_k`, fusion weights, and reranking choices.
5. **Strict Held-Out Separation:** Never inspect, tune prompts on, or iterate configurations using the `30` held-out test questions.
6. **Zero Answer Leakage:** Never index evaluation questions, expected answers, or ground-truth spans into Qdrant or BM25.
7. **Fair Experimental Comparisons:** Hold shared factors constant (e.g., identical corpus version, embedding model, LLM model, prompt template, and final `top_k` budget) when comparing retrieval/chunking strategies.
8. **No Fabricated Results:** Report only actual logged outputs from executed runs; mark unexecuted experiments or unverified metrics explicitly as not run / not verified.
