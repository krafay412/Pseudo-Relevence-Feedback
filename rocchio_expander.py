"""
Rocchio Algorithm for Pseudo-Relevance Feedback (PRF)
Implements query expansion based on top-retrieved documents.
Uses TF-IDF weighting to select meaningful expansion terms.
"""

import math


# Common English stopwords
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "it", "its", "this", "that", "these", "those",
    "as", "not", "no", "so", "if", "than", "then", "when", "which", "who",
    "what", "how", "all", "any", "both", "each", "more", "also", "into",
    "such", "up", "out", "about", "their", "they", "them", "we", "he", "she"
}


class RocchioExpander:
    """
    Expands queries by adding high TF-IDF terms from pseudo-relevant documents.
    """

    def __init__(self, bm25_retriever):

        self.retriever = bm25_retriever
        self.alpha = 1.0   # Weight for original query terms
        self.beta = 0.75   # Weight for pseudo-relevant document terms
        self.num_expansion_terms = 10

        # Pre-compute IDF for every term in the corpus
        # IDF rewards terms that are rare across the full collection
        self.idf = self._compute_idf()

    def _compute_idf(self):
        """
        Pre-compute IDF scores for all terms in the corpus.
        IDF = log(total_docs / number_of_docs_containing_term).
        Higher IDF means the term is rarer and more discriminative.
        """
        total_docs = len(self.retriever.corpus)
        doc_freq = {}  # how many documents contain each term

        for doc_text in self.retriever.corpus.values():
            # Use a set so each term is counted once per document
            unique_terms = set(doc_text.lower().split())
            for term in unique_terms:
                doc_freq[term] = doc_freq.get(term, 0) + 1

        # Compute IDF: terms appearing in every doc get IDF near 0
        idf = {}
        for term, df in doc_freq.items():
            idf[term] = math.log(total_docs / df)

        return idf

    def get_term_frequencies(self, doc_ids):
        """
        Count term frequencies across pseudo-relevant documents.
        Excludes stopwords so only meaningful content terms are counted.
        """
        term_freq = {}

        for doc_id in doc_ids:
            if doc_id in self.retriever.corpus:
                tokens = self.retriever.corpus[doc_id].lower().split()
                for token in tokens:
                    # Skip stopwords and very short tokens
                    if token not in STOPWORDS and len(token) > 2:
                        term_freq[token] = term_freq.get(token, 0) + 1

        return term_freq

    def rocchio_expand(self, query, top_k_feedback=10, num_expansion_terms=10):
        """
        Expand query using Rocchio PRF with TF-IDF weighted term selection.

        Step 1: Tokenize the original query
        Step 2: Retrieve top_k documents as pseudo-relevant set
        Step 3: Count term frequencies in pseudo-relevant documents
        Step 4: Score each candidate term by Rocchio formula weighted by IDF
        Step 5: Select top num_expansion_terms by score
        Step 6: Return expanded query string

        Args:
            query (str): Original query text
            top_k_feedback (int): Number of top docs used as pseudo-relevant set
            num_expansion_terms (int): Number of expansion terms to add

        Returns:
            str: Expanded query as a single string
        """

        # Step 1: Tokenize the original query
        query_tokens = query.lower().split()
        query_tokens_set = set(query_tokens)

        # Step 2: Retrieve top_k documents as pseudo-relevant set
        feedback_results = self.retriever.retrieve(query, top_k=top_k_feedback)
        pseudo_relevant_doc_ids = [doc_id for doc_id, _ in feedback_results]
        num_pseudo_docs = len(pseudo_relevant_doc_ids)

        # Step 3: Get term frequencies from pseudo-relevant documents
        term_frequencies = self.get_term_frequencies(pseudo_relevant_doc_ids)

        # Step 4: Score each candidate term using Rocchio + IDF weighting
        # rocchio_score = (beta * tf_in_pseudo_relevant / num_pseudo_docs) * idf(term)
        # IDF ensures we pick terms distinctive to these docs, not just common words
        rocchio_scores = {}

        for term, freq in term_frequencies.items():
            if term not in query_tokens_set:
                tf_weight = (self.beta * freq) / num_pseudo_docs
                idf_weight = self.idf.get(term, 0)
                rocchio_scores[term] = tf_weight * idf_weight

        # Step 5: Select top expansion terms by score
        sorted_terms = sorted(
            rocchio_scores.items(), key=lambda x: x[1], reverse=True
        )
        expansion_terms = [term for term, _ in sorted_terms[:num_expansion_terms]]

        # Step 6: Return expanded query — original tokens + expansion terms
        expanded_query = " ".join(query_tokens + expansion_terms)

        return expanded_query