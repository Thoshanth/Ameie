"""
Phase 2: Hybrid Retrieval & Memory
Configuration for Milvus Hybrid Search and Cross-Encoder Reranking
"""

from pymilvus import Collection, FieldSchema, CollectionSchema, DataType, connections
from sentence_transformers import CrossEncoder
from typing import List
from dataclasses import dataclass

@dataclass
class Document:
    page_content: str
    metadata: dict

class HybridRetriever:
    def __init__(self, collection_name: str, dim: int = 768):
        # Configure Milvus Vector Database
        self.collection_name = collection_name
        self.milvus_connected = False
        try:
            connections.connect(alias="default", host="localhost", port="19530", timeout=2.0)
            self._init_collection(dim)
            self.milvus_connected = True
            print("Successfully connected to Milvus.")
        except Exception as e:
            print(f"Warning: Could not connect to Milvus ({e}). Running without Milvus backend.")
        
        # Dense Retrieval (Semantic) combined with Sparse Lexical Search
        # Cross encoder for Retrieve-then-Rerank strategy
        self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def _init_collection(self, dim: int):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR) # BM25 Space
        ]
        schema = CollectionSchema(fields, "Hybrid search collection for AMEIE")
        self.collection = Collection(name=self.collection_name, schema=schema)
        
        # Create Search Indexes
        self.collection.create_index("dense_vector", {"index_type": "HNSW", "metric_type": "L2", "params": {"M": 8, "efConstruction": 200}})
        self.collection.create_index("sparse_vector", {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"})

    def get_dense_embedding(self, text: str) -> List[float]:
        """Mock Dense Embedding Generation"""
        return [0.0] * 768

    def get_sparse_embedding(self, text: str) -> dict:
        """Mock Sparse Embedding Generation (e.g., Splade or BGE-M3)"""
        return {"word_idx": 1.0}

    def hybrid_search(self, query: str, top_k: int = 10) -> List[Document]:
        """
        Executes Dense and Sparse Hybrid Search against the Vector DB.
        """
        dense_vec = self.get_dense_embedding(query)
        sparse_vec = self.get_sparse_embedding(query)

        # Hypothetical dense+sparse search dispatcher
        fetched_docs = [Document(page_content="mock relevant document", metadata={})]

        # Rerank Strategy Execution
        return self.rerank(query, fetched_docs, final_k=top_k // 2)

    def rerank(self, query: str, docs: List[Document], final_k: int = 5) -> List[Document]:
        """
        Retrieve-then-Rerank using a Cross-Encoder to maximize precision.
        """
        if not docs:
            return []
            
        pairs = [[query, doc.page_content] for doc in docs]
        scores = self.cross_encoder.predict(pairs)
        
        doc_scores = list(zip(docs, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return [doc for doc, score in doc_scores[:final_k]]
