"""
Information Retrieval System with BM25 and Pseudo-Relevance Feedback
This script demonstrates basic IR retrieval and evaluation on Cranfield.
"""

import ir_datasets
from bm25_retriever import BM25Retriever
from evaluator import Evaluator
from rocchio_expander import RocchioExpander
from word2vec_expander import Word2VecExpander
from hybrid_expander import HybridExpander
from tqdm import tqdm


def main():
    """Main function to run the IR system."""
    
    # Step 1: Initialize retriever and load corpus
    print("\n=== Step 1: Load Corpus ===")
    retriever = BM25Retriever()
    retriever.load_corpus()
    
    # Step 2: Build BM25 index
    print("\n=== Step 2: Build BM25 Index ===")
    retriever.build_index()
    
    # Step 3: Load queries from dataset
    print("\n=== Step 3: Load Queries ===")
    dataset = ir_datasets.load("cranfield")
    queries = {}
    for query in dataset.queries_iter():
        queries[query.query_id] = query.text
    print(f"Loaded {len(queries)} queries")
    
    # Step 4: Run retrieval for all queries
    print("\n=== Step 4: Run Retrieval ===")
    run_results = {}
    for query_id, query_text in tqdm(queries.items(), desc="Retrieving"):
        # Retrieve top 10 documents for each query
        results = retriever.retrieve(query_text, top_k=1000)
        
        # Convert results to format: {doc_id: score}
        run_results[query_id] = {doc_id: score for doc_id, score in results}
    
    print(f"Retrieval complete for {len(run_results)} queries")
    
    # Step 5: Load qrels and evaluate
    print("\n=== Step 5: Evaluate Results (Baseline BM25) ===")
    evaluator = Evaluator()
    evaluator.load_qrels()
    
    # Evaluate retrieval results
    eval_results = evaluator.evaluate(run_results)
    
    # Print baseline evaluation metrics
    print("\n=== Baseline BM25 Results ===")
    print(f"Mean Average Precision (MAP):  {eval_results['map']:.4f}")
    print(f"NDCG@10:                       {eval_results['ndcg_10']:.4f}")
    
    baseline_map = eval_results['map']
    baseline_ndcg = eval_results['ndcg_10']
    
    # Show top 5 queries by MAP
    print("\nTop 5 Queries by MAP:")
    per_query = eval_results['per_query_results']
    sorted_queries = sorted(per_query.items(), key=lambda x: x[1]['map'], reverse=True)
    for i, (qid, metrics) in enumerate(sorted_queries[:5], 1):
        print(f"  {i}. Query {qid}: MAP={metrics['map']:.4f}, NDCG@10={metrics['ndcg_cut_10']:.4f}")
    
    # Step 6: Rocchio Pseudo-Relevance Feedback
    print("\n=== Step 6: Rocchio PRF Query Expansion ===")
    rocchio_expander = RocchioExpander(retriever)
    
    run_results_rocchio = {}
    for query_id, query_text in tqdm(queries.items(), desc="Expanding & Retrieving"):
        # Expand query using Rocchio algorithm
        expanded_query = rocchio_expander.rocchio_expand(query_text, top_k_feedback=10, num_expansion_terms=10)
        
        # Retrieve top 1000 documents with expanded query
        results = retriever.retrieve(expanded_query, top_k=1000)
        
        # Convert results to format: {doc_id: score}
        run_results_rocchio[query_id] = {doc_id: score for doc_id, score in results}
    
    print(f"Rocchio expansion and retrieval complete for {len(run_results_rocchio)} queries")
    
    # Evaluate Rocchio results
    print("\n=== Step 7: Evaluate Rocchio Results ===")
    eval_results_rocchio = evaluator.evaluate(run_results_rocchio)
    
    # Print Rocchio evaluation metrics
    print("\n=== Rocchio PRF Results ===")
    print(f"Mean Average Precision (MAP):  {eval_results_rocchio['map']:.4f}")
    print(f"NDCG@10:                       {eval_results_rocchio['ndcg_10']:.4f}")
    
    rocchio_map = eval_results_rocchio['map']
    rocchio_ndcg = eval_results_rocchio['ndcg_10']
    
    # Step 8: Word2Vec Semantic Expansion
    print("\n=== Step 8: Word2Vec Semantic Expansion ===")
    word2vec_expander = Word2VecExpander()
    word2vec_expander.load_model()
    
    run_results_word2vec = {}
    for query_id, query_text in tqdm(queries.items(), desc="Expanding & Retrieving"):
        # Expand query using Word2Vec semantic similarity
        expanded_query = word2vec_expander.word2vec_expand(query_text, top_n_neighbors=3)
        
        # Retrieve top 1000 documents with expanded query
        results = retriever.retrieve(expanded_query, top_k=1000)
        
        # Convert results to format: {doc_id: score}
        run_results_word2vec[query_id] = {doc_id: score for doc_id, score in results}
    
    print(f"Word2Vec expansion and retrieval complete for {len(run_results_word2vec)} queries")
    
    # Evaluate Word2Vec results
    print("\n=== Step 9: Evaluate Word2Vec Results ===")
    eval_results_word2vec = evaluator.evaluate(run_results_word2vec)
    
    # Print Word2Vec evaluation metrics
    print("\n=== Word2Vec Results ===")
    print(f"Mean Average Precision (MAP):  {eval_results_word2vec['map']:.4f}")
    print(f"NDCG@10:                       {eval_results_word2vec['ndcg_10']:.4f}")
    
    word2vec_map = eval_results_word2vec['map']
    word2vec_ndcg = eval_results_word2vec['ndcg_10']
    
    # Step 10: Hybrid Expansion (Rocchio + Word2Vec)
    print("\n=== Step 10: Hybrid Expansion (Rocchio + Word2Vec) ===")
    hybrid_expander = HybridExpander(rocchio_expander, word2vec_expander)
    
    run_results_hybrid = {}
    for query_id, query_text in tqdm(queries.items(), desc="Expanding & Retrieving"):
        # Expand query using hybrid method combining Rocchio and Word2Vec
        expanded_query = hybrid_expander.hybrid_expand(query_text, rocchio_terms=10, w2v_neighbors=2)
        
        # Retrieve top 1000 documents with expanded query
        results = retriever.retrieve(expanded_query, top_k=1000)
        
        # Convert results to format: {doc_id: score}
        run_results_hybrid[query_id] = {doc_id: score for doc_id, score in results}
    
    print(f"Hybrid expansion and retrieval complete for {len(run_results_hybrid)} queries")
    
    # Evaluate Hybrid results
    print("\n=== Step 11: Evaluate Hybrid Results ===")
    eval_results_hybrid = evaluator.evaluate(run_results_hybrid)
    
    # Print Hybrid evaluation metrics
    print("\n=== Hybrid Results ===")
    print(f"Mean Average Precision (MAP):  {eval_results_hybrid['map']:.4f}")
    print(f"NDCG@10:                       {eval_results_hybrid['ndcg_10']:.4f}")
    
    hybrid_map = eval_results_hybrid['map']
    hybrid_ndcg = eval_results_hybrid['ndcg_10']
    
    # Comparison: All four methods
    print("\n" + "="*60)
    print("=== Comprehensive Comparison: All Methods ===")
    print("="*60)
    
    # Calculate improvements
    rocchio_map_improvement = ((rocchio_map - baseline_map) / baseline_map * 100) if baseline_map > 0 else 0
    rocchio_ndcg_improvement = ((rocchio_ndcg - baseline_ndcg) / baseline_ndcg * 100) if baseline_ndcg > 0 else 0
    
    word2vec_map_improvement = ((word2vec_map - baseline_map) / baseline_map * 100) if baseline_map > 0 else 0
    word2vec_ndcg_improvement = ((word2vec_ndcg - baseline_ndcg) / baseline_ndcg * 100) if baseline_ndcg > 0 else 0
    
    hybrid_map_improvement = ((hybrid_map - baseline_map) / baseline_map * 100) if baseline_map > 0 else 0
    hybrid_ndcg_improvement = ((hybrid_ndcg - baseline_ndcg) / baseline_ndcg * 100) if baseline_ndcg > 0 else 0
    
    # Print comparison table
    print("\nMean Average Precision (MAP):")
    print(f"  Baseline BM25:  {baseline_map:.4f} (baseline)")
    print(f"  Rocchio PRF:    {rocchio_map:.4f} ({rocchio_map_improvement:+.2f}%)")
    print(f"  Word2Vec:       {word2vec_map:.4f} ({word2vec_map_improvement:+.2f}%)")
    print(f"  Hybrid:         {hybrid_map:.4f} ({hybrid_map_improvement:+.2f}%)")
    
    print("\nNDCG@10:")
    print(f"  Baseline BM25:  {baseline_ndcg:.4f} (baseline)")
    print(f"  Rocchio PRF:    {rocchio_ndcg:.4f} ({rocchio_ndcg_improvement:+.2f}%)")
    print(f"  Word2Vec:       {word2vec_ndcg:.4f} ({word2vec_ndcg_improvement:+.2f}%)")
    print(f"  Hybrid:         {hybrid_ndcg:.4f} ({hybrid_ndcg_improvement:+.2f}%)")
    
    # Determine best method
    all_methods = [
        ("Baseline", baseline_map, baseline_ndcg),
        ("Rocchio", rocchio_map, rocchio_ndcg),
        ("Word2Vec", word2vec_map, word2vec_ndcg),
        ("Hybrid", hybrid_map, hybrid_ndcg)
    ]
    
    best_method_map = max(all_methods, key=lambda x: x[1])
    best_method_ndcg = max(all_methods, key=lambda x: x[2])
    
    print("\n" + "="*60)
    print(f"Best method by MAP:    {best_method_map[0]} ({best_method_map[1]:.4f})")
    print(f"Best method by NDCG@10: {best_method_ndcg[0]} ({best_method_ndcg[2]:.4f})")
    print("="*60)
    print("IR System with hybrid expansion methods evaluation complete!")


if __name__ == "__main__":
    main()
