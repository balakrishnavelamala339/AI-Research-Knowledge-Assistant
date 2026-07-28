from collections import Counter
from typing import Dict, Any

from sqlalchemy.orm import Session

from src.database.models import Document, QueryLog
from src.vector_store.manager import VectorStoreManager


def compute_system_stats(db: Session, vector_store: VectorStoreManager) -> Dict[str, Any]:
    documents = db.query(Document).all()
    total_documents = len(documents)
    total_chunks = sum(d.total_chunks or 0 for d in documents)
    category_distribution = dict(Counter(d.category for d in documents if d.category))

    query_logs = db.query(QueryLog).all()
    total_questions = len(query_logs)

    doc_query_counts = Counter()
    for log in query_logs:
        if log.doc_ids_referenced:
            for doc_id in log.doc_ids_referenced.split(","):
                if doc_id:
                    doc_query_counts[doc_id] += 1

    doc_name_lookup = {d.doc_id: d.file_name for d in documents}
    top_documents = [
        {"doc_id": doc_id, "file_name": doc_name_lookup.get(doc_id, "unknown"), "query_count": count}
        for doc_id, count in doc_query_counts.most_common(5)
    ]

    return {
        "total_documents": total_documents,
        "total_chunks_processed": total_chunks,
        "total_embeddings_in_store": vector_store.total_chunk_count(),
        "category_distribution": category_distribution,
        "total_questions_answered": total_questions,
        "top_queried_documents": top_documents,
    }