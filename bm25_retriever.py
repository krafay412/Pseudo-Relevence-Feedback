import ir_datasets
from rank_bm25 import BM25Okapi
from tqdm import tqdm


class BM25Retriever:

   # Loads documents, builds a BM25 index, and retrieves relevant documents.

    
    def __init__(self):
        self.corpus = {}  # doc_id -> document text
        self.tokenized_corpus = []  # list of tokenized documents
        self.bm25_index = None
        self.doc_ids = []  # mapping from index position to doc_id
    
    def load_corpus(self):
        """
        Load the Cranfield corpus from ir_datasets.
        Stores documents as {doc_id: document_text}.
        """
        print("Loading Cranfield corpus from ir_datasets...")
        dataset = ir_datasets.load("cranfield")
        
        for doc in tqdm(dataset.docs_iter(), desc="Loading documents"):
            self.corpus[doc.doc_id] = doc.text
        
        print(f"Loaded {len(self.corpus)} documents")
    
    def build_index(self):
        """
        Build BM25 index from the corpus.
        Tokenizes documents (lowercase, split on whitespace) and creates BM25Okapi index.
        """
        print("Building BM25 index...")
        
        # Tokenize all documents
        for doc_id in tqdm(self.corpus, desc="Tokenizing documents"):
            doc_text = self.corpus[doc_id]
            # Simple tokenization: lowercase and split on whitespace
            tokens = doc_text.lower().split()
            self.tokenized_corpus.append(tokens)
            self.doc_ids.append(doc_id)
        
        # Build BM25 index
        self.bm25_index = BM25Okapi(self.tokenized_corpus)
        print(f"BM25 index built with {len(self.tokenized_corpus)} documents")
    
    def retrieve(self, query, top_k=10):
        """
        Retrieve top_k documents for a given query.
        """
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get scores for all documents
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top_k results
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = [(self.doc_ids[idx], scores[idx]) for idx in top_indices]
        return results
