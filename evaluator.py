import ir_datasets
import math
from tqdm import tqdm


class Evaluator:

    #Loads relevance judgments and evaluates retrieval results.

    def __init__(self):
        self.qrels = {}  # query_id -> {doc_id -> relevance_score}

    def load_qrels(self):
        """
        Load relevance judgments (qrels) from Cranfield dataset.
        Stores qrels as {query_id: {doc_id: relevance_score}}.
        """
        print("Loading Cranfield qrels from ir_datasets...")
        dataset = ir_datasets.load("cranfield")

        for qrel in tqdm(dataset.qrels_iter(), desc="Loading qrels"):
            qid = qrel.query_id
            if qid not in self.qrels:
                self.qrels[qid] = {}
            self.qrels[qid][qrel.doc_id] = qrel.relevance

        print(f"Loaded qrels for {len(self.qrels)} queries")

    def calculate_map(self, query_id, ranked_docs):
        """
        Calculate Average Precision for a single query.
        Divides by TOTAL relevant docs in qrels, not just retrieved ones.
        """
        if query_id not in self.qrels:
            return 0.0

        relevant_docs = self.qrels[query_id]

        # Total relevant docs in the whole collection (not just what we retrieved)
        total_relevant = sum(1 for r in relevant_docs.values() if r > 0)
        if total_relevant == 0:
            return 0.0

        # Sort retrieved docs by score descending
        sorted_docs = sorted(ranked_docs.items(), key=lambda x: x[1], reverse=True)

        precisions = []
        num_relevant_found = 0

        for rank, (doc_id, _) in enumerate(sorted_docs, 1):
            if doc_id in relevant_docs and relevant_docs[doc_id] > 0:
                num_relevant_found += 1
                precisions.append(num_relevant_found / rank)

        # Divide by TOTAL relevant, not just found 
        return sum(precisions) / total_relevant

    def calculate_ndcg(self, query_id, ranked_docs, k=10):
        """
        Calculate NDCG@k for a single query using graded relevance.
        """
        if query_id not in self.qrels:
            return 0.0

        relevant_docs = self.qrels[query_id]

        # Sort retrieved docs by score descending
        sorted_docs = sorted(ranked_docs.items(), key=lambda x: x[1], reverse=True)[:k]

        # DCG: sum of relevance / log2(rank + 1)
        dcg = 0.0
        for rank, (doc_id, _) in enumerate(sorted_docs, 1):
            rel = relevant_docs.get(doc_id, 0)
            if rel > 0:
                dcg += rel / math.log2(rank + 1)

        # IDCG: ideal DCG using best possible ranking
        ideal_rels = sorted(
            [r for r in relevant_docs.values() if r > 0], reverse=True
        )[:k]
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal_rels))

        return dcg / idcg if idcg > 0 else 0.0

    def evaluate(self, run_results):
        """
        Evaluate retrieval results against qrels for all queries.
        """
        map_scores = {}
        ndcg_scores = {}

        for query_id, ranked_docs in run_results.items():
            map_scores[query_id] = self.calculate_map(query_id, ranked_docs)
            ndcg_scores[query_id] = self.calculate_ndcg(query_id, ranked_docs, k=10)

        avg_map = sum(map_scores.values()) / len(map_scores) if map_scores else 0.0
        avg_ndcg = sum(ndcg_scores.values()) / len(ndcg_scores) if ndcg_scores else 0.0

        per_query_results = {
            qid: {"map": map_scores[qid], "ndcg_cut_10": ndcg_scores[qid]}
            for qid in map_scores
        }

        return {"map": avg_map, "ndcg_10": avg_ndcg, "per_query_results": per_query_results}