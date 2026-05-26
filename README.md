# Information Retrieval System with Pseudo-Relevance Feedback

A Python-based Information Retrieval system implementing BM25 ranking and evaluation on the Cranfield dataset.

## Features

- **BM25 Ranking**: Uses the BM25Okapi algorithm for document retrieval
- **Cranfield Dataset**: Loads documents and queries from the classic Cranfield collection via `ir_datasets`
- **Evaluation Metrics**: Computes MAP (Mean Average Precision) and NDCG@10
- **Simple & Beginner-Friendly**: Straightforward code without complex abstractions

## Project Structure

```
ir_project/
├── main.py              # Main script to run the IR system
├── bm25_retriever.py    # BM25 retriever implementation
├── evaluator.py         # Evaluation metrics computation
├── requirements.txt     # Project dependencies
└── README.md           # This file
```

## Installation

1. Clone or download the project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dependencies

- `rank_bm25`: BM25 ranking algorithm
- `ir_datasets`: Interface to standard IR datasets (Cranfield, TREC, etc.)
- `ir_measures`: Pure Python evaluation metrics (no compilation needed)
- `gensim`: Natural language processing (for future PRF enhancements)
- `numpy`: Numerical computing
- `tqdm`: Progress bars

## Usage

Run the main script:
```bash
python main.py
```

This will:
1. Load the Cranfield corpus (~1,400 documents)
2. Build a BM25 index
3. Load 225 Cranfield topics as queries
4. Retrieve top-10 documents for each query
5. Evaluate using MAP and NDCG@10 metrics
6. Print evaluation results

## Classes

### BM25Retriever
Handles document indexing and retrieval using BM25 algorithm.

**Methods:**
- `load_corpus()`: Loads Cranfield documents
- `build_index()`: Tokenizes documents and builds BM25 index
- `retrieve(query, top_k=10)`: Retrieves top-k documents for a query

### Evaluator
Evaluates retrieval results against relevance judgments.

**Methods:**
- `load_qrels()`: Loads relevance judgments from Cranfield dataset
- `evaluate(run_results, metric="map")`: Computes MAP and NDCG@10

## Output Example

```
=== Step 1: Load Corpus ===
Loading Cranfield corpus from ir_datasets...
Loaded 1,400 documents

=== Step 2: Build BM25 Index ===
Building BM25 index...
BM25 index built with 1,400 documents

=== Step 3: Load Queries ===
Loaded 225 queries

=== Step 4: Run Retrieval ===
Retrieval complete for 225 queries

=== Step 5: Evaluate Results ===
Loading Cranfield qrels from ir_datasets...
Loaded qrels for 225 queries

=== Evaluation Results ===
Mean Average Precision (MAP):  0.4500
NDCG@10:                       0.5800

Top 5 Queries by MAP:
  1. Query 1: MAP=0.8500, NDCG@10=0.9200
  2. Query 2: MAP=0.7600, NDCG@10=0.8800
  ...
```

## Dataset

The **Cranfield Collection** is a classic dataset in IR research:
- ~1,400 documents (abstracts of aeronautical papers)
- 225 queries (information requests)
- ~5,900 relevance judgments
- Fully open and free to use (no authentication required)

## Future Enhancements

- Implement Pseudo-Relevance Feedback (PRF) for query expansion
- Add LM (Language Model) retrieval as an alternative to BM25
- Implement more evaluation metrics (NDCG@20, P@10, etc.)
- Add result caching for faster re-evaluation
- Support custom query collections

## License

Educational use only. Cranfield dataset is public and freely available.
