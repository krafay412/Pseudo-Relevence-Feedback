"""
Word2Vec Semantic Query Expansion
Expands queries by finding semantically similar words using Word2Vec embeddings.
"""

import gensim.downloader as api


class Word2VecExpander:
    """
    Implements semantic query expansion using Word2Vec embeddings.
    Finds semantically similar terms to expand queries for better retrieval.
    """
    
    def __init__(self):
        """
        Initialize Word2VecExpander.
        Sets model to None initially (lazy loading in load_model).
        """
        self.model = None
        self.model_name = "word2vec-google-news-300"
    
    def load_model(self):
        """
        Load pre-trained Word2Vec model using gensim.
        This is the Google News Word2Vec model: 300-dimensional embeddings
        trained on ~100 billion words from Google News articles.
        Large file (~1.5GB) - downloads and caches locally on first use.
        """
        print(f"Loading {self.model_name} model (this may take a minute on first run)...")
        self.model = api.load(self.model_name)
        print("Word2Vec model loaded.")
    
    def get_semantic_neighbors(self, term, top_n=3):
        """
        Get semantically similar words for a given term using Word2Vec.
        Word2Vec measures semantic similarity by cosine distance in embedding space.
        Words that appear in similar contexts have similar vectors.
        
        Args:
            term (str): The word to find neighbors for
            top_n (int): Number of similar words to return (default: 3)
        
        Returns:
            list of tuples: [(similar_word, similarity_score), ...] or [] if not found
        """
        if self.model is None:
            return []
        
        try:
            # most_similar returns list of (word, similarity_score) tuples
            neighbors = self.model.most_similar(term, topn=top_n)
            return neighbors
        except KeyError:
            # Term not in vocabulary
            return []
    
    def word2vec_expand(self, query, top_n_neighbors=3):
        """
        Expand query by adding semantically similar words found via Word2Vec.
        
        Step 1: Tokenize query (lowercase, split on whitespace)
        Step 2: For each token, find top_n semantically similar words
        Step 3: Collect expansion words, skip any already in original query
        Step 4: Return expanded query string
        
        Args:
            query (str): Original query text
            top_n_neighbors (int): Number of semantic neighbors per term (default: 3)
        
        Returns:
            str: Expanded query string
        """
        
        # Step 1: Tokenize query (lowercase, split on whitespace)
        query_tokens = query.lower().split()
        query_tokens_set = set(query_tokens)
        
        # Step 2: For each token, find semantic neighbors
        expansion_words = []
        for token in query_tokens:
            neighbors = self.get_semantic_neighbors(token, top_n=top_n_neighbors)
            for neighbor_word, similarity_score in neighbors:
                # Step 3: Skip words already in original query
                if neighbor_word.lower() not in query_tokens_set:
                    expansion_words.append(neighbor_word.lower())
        
        # Step 4: Return expanded query (original + expansion words)
        expanded_query = " ".join(query_tokens + expansion_words)
        
        return expanded_query
