# IR Project Report — Pseudo-Relevance Feedback with Query Expansion

## 1. Introduction

Keyword-based retrieval systems like BM25 rely on exact term matches between queries and documents, often missing relevant content when queries use different terminology. This vocabulary mismatch problem limits retrieval quality in specialized domains. The goal of this project is to implement and compare Pseudo-Relevance Feedback (PRF) based query expansion methods to improve retrieval performance on the Cranfield benchmark, a standard dataset in information retrieval research.

## 2. System Overview

The system implements a multi-stage retrieval pipeline: BM25 baseline retrieval is followed by three expansion methods—Rocchio PRF (corpus-based term weighting), Word2Vec semantic expansion (pre-trained embeddings), and Hybrid merger (combining both)—all evaluated against ground-truth relevance judgments using MAP and NDCG@10. The Cranfield dataset contains 1,400 documents on aeronautics, 225 queries, and 5,900 relevance judgments, providing a controlled benchmark for comparison.

## 3. Implementation Details

- **BM25Retriever**: Implements BM25Okapi ranking algorithm using the `rank_bm25` library. Loads the Cranfield corpus from `ir_datasets`, tokenizes documents with lowercase splitting, and ranks documents by relevance score.

- **RocchioExpander**: Applies the Rocchio algorithm with TF-IDF weighting. Retrieves top-k pseudo-relevant documents, computes term frequencies filtered by stopword removal and length ≥3 characters, and ranks expansion terms by IDF-weighted Rocchio score: `(beta × tf / num_pseudo_docs) × idf`.

- **Word2VecExpander**: Uses Google News Word2Vec embeddings (300-dimensional, 3M vocabulary) via `gensim.downloader`. For each query term, retrieves semantically similar words using cosine distance in embedding space; handles out-of-vocabulary gracefully.

- **HybridExpander**: Merges Rocchio and Word2Vec expansions with weighted scoring (Rocchio: 0.7, Word2Vec: 0.3). Filters Word2Vec terms against the Rocchio IDF vocabulary to remove out-of-domain terms; terms appearing in both methods receive combined weight (1.0), rewarding consensus.

## 4. Results

| Method        | MAP    | NDCG@10 | vs Baseline     |
|---------------|--------|---------|-----------------|
| BM25 Baseline | 0.2358 | 0.2738  | —               |
| Rocchio PRF   | 0.2454 | 0.2784  | +4.06% / +1.71% |
| Word2Vec      | 0.1992 | 0.2305  | -15.54% / -15.80% |
| Hybrid        | 0.2454 | 0.2784  | +4.06% / +1.71% |

## 5. Analysis

Rocchio achieved a 4.06% improvement in MAP and 1.71% in NDCG@10 over baseline BM25. This success stems from the algorithm's use of IDF weighting, which selects discriminative terms from pseudo-relevant documents. By excluding high-frequency stopwords and penalizing terms that appear across many documents, Rocchio identifies domain-specific expansion terms that genuinely improve recall without harming precision.

Word2Vec degraded performance by 15.54% MAP and 15.80% NDCG@10, revealing a critical domain mismatch problem. The Google News Word2Vec model was trained on general news articles, not specialized aeronautics literature. Consequently, it maps domain terms like "aircraft" and "wing" to semantically related but informationally distant news concepts, adding noise that overwhelms the expansion benefit.

The Hybrid method matched Rocchio's performance exactly (not between them, as might be expected), demonstrating that the IDF-based filtering mechanism successfully suppressed out-of-domain Word2Vec noise. Nearly all Word2Vec expansion terms fell outside the Cranfield vocabulary and were filtered out, leaving the expansion set dominated by Rocchio terms. This result validates the hybrid approach's filtering strategy while highlighting the importance of vocabulary alignment in multi-method ensemble systems.

## 6. References

- Rocchio, J.J. (1971). Relevance Feedback in Information Retrieval. The SMART Retrieval System. Prentice-Hall.

- Mikolov, T. et al. (2013). Distributed Representations of Words and Phrases and their Compositionality. In Advances in Neural Information Processing Systems (NeurIPS).

- Robertson, S. & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389.
