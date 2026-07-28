from typing import List,Dict, Any

import chromadb
from sentence_transformers import SentenceTransformer

from config.settings import settings

class VectorStoreManager:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=settings.vector_db_dir)
        self.collection = self.client.get_or_create_collection(name="documents")
        self.embedder = SentenceTransformer(settings.embedding_model)
    def index_chunks(self,chunks:List[Dict[str, Any]])->int:
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        embedding =self.embedder.encode(texts,show_progress_bar=False).tolist()

        self.collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            embedding = embeddings,
            documents=texts,
            metadatas=[
                {"doc_id":c["doc_id"], "page_number" : c["page_number"], "file_name": c.get("file_name","")}
                for c in chunks
            ],
        )
        return len(chunks)

    def semantic_search(self, query:str, top_k:int =4, doc_ids:List[str]=None) -> List[Dict[str,Any]]:
        query_embedding=self.embedder.encode([query]).tolist()

        where_filter ={"doc_id":{"$in":doc_ids}} if doc_ids else None
        
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where_filter,
        )

        hits=[]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0] if "distances" in results else [None]*len(docs)

        for text, meta, dist in zip(docs, metas, distances):
            hits.append({
                "text":text,
                "doc_id": meta.get("doc_id"),
                "file_name": meta.get("file_name"),
                "page_number": meta.get("page_number"),
                "distance": dist,
            })
        return hits

    def delete_document_chunks(self,doc_id:str):
        self.collection.delete(where={"doc_id":doc_id})

    def total_chunk_count(self) -> int:
        return self.collection.count()
    