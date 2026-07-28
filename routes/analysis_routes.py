"""
Higher-level document intelligence endpoints: summarize, compare, classify.
"""
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.database.models import Document
from src.vector_store.manager import VectorStoreManager
from src.rag.summarizer import DocumentSummarizer
from src.rag.comparator import DocumentComparator
from src.ml.predictor import classifier

router = APIRouter(prefix="/analysis", tags=["Summarization, Comparison & Classification"])

_vector_store = VectorStoreManager()
_summarizer = DocumentSummarizer(_vector_store)
_comparator = DocumentComparator(_vector_store)


class CompareRequest(BaseModel):
    doc_ids: List[str]
    topic: str = ""


@router.get("/summarize/{doc_id}")
def summarize_document(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return _summarizer.summarize(doc_id, doc.file_name)


@router.post("/compare")
def compare_documents(payload: CompareRequest, db: Session = Depends(get_db)):
    if len(payload.doc_ids) < 2:
        raise HTTPException(status_code=400, detail="Provide at least two doc_ids to compare.")

    docs = db.query(Document).filter(Document.doc_id.in_(payload.doc_ids)).all()
    if len(docs) != len(payload.doc_ids):
        raise HTTPException(status_code=404, detail="One or more documents not found.")

    doc_names = {d.doc_id: d.file_name for d in docs}
    return _comparator.compare(payload.doc_ids, doc_names, topic=payload.topic)


@router.get("/classify/{doc_id}")
def classify_document(doc_id: str, db: Session = Depends(get_db)):
    """Returns the stored classification for an already-processed document.
    Classification itself happens automatically during ingestion (see
    routes/document_routes.py::process_pdf_pipeline)."""
    doc = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if not doc.category:
        raise HTTPException(status_code=409, detail="Document has not been classified yet.")
    return {"doc_id": doc_id, "category": doc.category, "confidence": doc.category_confidence}