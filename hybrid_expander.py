"""
Hybrid Query Expansion
Combines Rocchio PRF and Word2Vec semantic expansion for enhanced retrieval.
"""


class HybridExpander:
    """
    Implements hybrid query expansion combining Rocchio and Word2Vec methods.
    Leverages both corpus-based (Rocchio) and semantic (Word2Vec) signals.
    """
    
    def __init__(self, rocchio_expander, word2vec_expander):
        """
        Initialize HybridExpander with both expansion methods.
        
        Args:
            rocchio_expander (RocchioExpander): Rocchio PRF expander instance
            word2vec_expander (Word2VecExpander): Word2Vec semantic expander instance
        """
        self.rocchio = rocchio_expander
        self.word2vec = word2vec_expander
        
        # Rocchio weighted higher because it uses in-domain corpus terms
        self.rocchio_weight = 0.7
        self.word2vec_weight = 0.3
    
    def hybrid_expand(self, query, rocchio_terms=10, w2v_neighbors=2):
        """
        Expand query using combination of Rocchio and Word2Vec methods.
        
        Step 1: Tokenize original query and create set for filtering
        Step 2: Get Rocchio expansion terms from corpus-based PRF
        Step 3: Get Word2Vec semantic neighbors
        Step 4: Filter Word2Vec terms against corpus vocabulary (IDF keys)
        Step 5: Score and merge terms (overlap gets maximum score)
        Step 6: Select top 10 terms by combined score
        Step 7: Return expanded query string
        
        Args:
            query (str): Original query text
            rocchio_terms (int): Number of Rocchio expansion terms (default: 10)
            w2v_neighbors (int): Number of Word2Vec neighbors per term (default: 2)
        
        Returns:
            str: Hybrid expanded query string
        """
        
        # Step 1: Tokenize original query (lowercase, split), create set
        query_tokens = query.lower().split()
        query_tokens_set = set(query_tokens)
        
        # Step 2: Get Rocchio expansion terms
        # rocchio_expand returns: original_tokens + expansion_terms joined by space
        rocchio_expanded = self.rocchio.rocchio_expand(
            query, top_k_feedback=10, num_expansion_terms=rocchio_terms
        )
        rocchio_all_tokens = rocchio_expanded.lower().split()
        # Extract only NEW terms added by Rocchio (not in original query)
        rocchio_new_terms = [t for t in rocchio_all_tokens if t not in query_tokens_set]
        rocchio_terms_set = set(rocchio_new_terms)
        
        # Step 3: Get Word2Vec expansion words
        # word2vec_expand returns: original_tokens + expansion_words joined by space
        w2v_expanded = self.word2vec.word2vec_expand(query, top_n_neighbors=w2v_neighbors)
        w2v_all_tokens = w2v_expanded.lower().split()
        # Extract only NEW terms added by Word2Vec (not in original query)
        w2v_new_terms = [t for t in w2v_all_tokens if t not in query_tokens_set]
        w2v_terms_set = set(w2v_new_terms)
        
        # Step 4: Filter Word2Vec terms against corpus vocabulary
        # Only keep Word2Vec words that appear in the corpus (via IDF vocabulary)
        # This removes out-of-vocabulary or hallucinated terms
        w2v_filtered_terms = {t for t in w2v_terms_set if t in self.rocchio.idf}
        
        # Step 5: Score and merge terms from both sources
        term_scores = {}
        
        # Score Rocchio terms
        for term in rocchio_terms_set:
            term_scores[term] = self.rocchio_weight
        
        # Score Word2Vec terms (filtered)
        for term in w2v_filtered_terms:
            if term in term_scores:
                # Term appears in both: reward overlap with sum of weights
                term_scores[term] = self.rocchio_weight + self.word2vec_weight
            else:
                # Term only from Word2Vec
                term_scores[term] = self.word2vec_weight
        
        # Step 6: Sort by score descending and select top 10
        sorted_terms = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)
        top_expansion_terms = [term for term, _ in sorted_terms[:10]]
        
        # Step 7: Return expanded query (original tokens + expansion terms)
        expanded_query = " ".join(query_tokens + top_expansion_terms)
        
        return expanded_query
