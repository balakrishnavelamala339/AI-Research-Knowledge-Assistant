import os
import uuid
from datetime import datetime 
from fastapi import APIRouter,UploadFile,File,HTTPException,BackgroundTasks,Depends
from sqlalchemy.orm import Session

from config.settings import settings
from src.database.base import get_db
from src.database.models import Document
from src.document_processing.pdf_parser import PDFParser
from src.document_processing.chunker import TextChunker
from src.vector_store.manager import VectorStoreManager
from src.ml.predictor import classifier

router = APIRouter(prefix="/documents",tags=["Document Mangement"])

os.makedirs(settings.raw_docs_dir,exist_ok=True)

_parser=PDFParser()
_chunker = TextChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
_vector_store = VectorStoreManager()



def process_pdf_pipeline(doc_id: str, file_path: str, file_name: str, db_session_factory):
    """Runs the full ingestion pipeline for one document. Designed to be safe
    to re-run (used for both initial processing and /reprocess)."""
    db = db_session_factory()
    try:
        doc = db.query(Document).filter(Document.doc_id == doc_id).first()
        if not doc:
            return

        doc.processing_status = "PROCESSING"
        db.commit()

        pages, total_pages = _parser.extract_text_with_metadata(file_path, doc_id)
        chunks = _chunker.create_chunks(pages)
        for c in chunks:
            c["file_name"] = file_name

        _vector_store.delete_document_chunks(doc_id)  # clean slate on reprocess
        indexed_count = _vector_store.index_chunks(chunks)

        # Best-effort classification - a missing trained model shouldn't fail ingestion
        try:
            full_text = "\n".join(p["text"] for p in pages)
            prediction = classifier.predict(full_text)
            doc.category = prediction["category"]
            doc.category_confidence = int(prediction["confidence"])
        except FileNotFoundError:
            doc.category = None

        doc.total_pages = total_pages
        doc.total_chunks = indexed_count
        doc.processing_status = "PROCESSED"
        db.commit()
    except Exception:
        doc = db.query(Document).filter(Document.doc_id == doc_id).first()
        if doc:
            doc.processing_status = "FAILED"
            db.commit()
        raise
    finally:
        db.close()


@router.post("/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = str(uuid.uuid4())
    file_path = os.path.join(settings.raw_docs_dir, f"{doc_id}_{file.filename}")

    with open(file_path, "wb") as f:
        f.write(await file.read())

    doc = Document(
        doc_id=doc_id,
        file_name=file.filename,
        file_path=file_path,
        upload_timestamp=datetime.utcnow(),
        processing_status="PENDING",
    )
    db.add(doc)
    db.commit()

    from src.database.base import SessionLocal
    background_tasks.add_task(process_pdf_pipeline, doc_id, file_path, file.filename, SessionLocal)

    return {"message": "Document uploaded. Processing started.", "doc_id": doc_id, "status": "PENDING"}


@router.get("")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).all()
    return [
        {
            "doc_id": d.doc_id,
            "file_name": d.file_name,
            "upload_timestamp": d.upload_timestamp,
            "total_pages": d.total_pages,
            "total_chunks": d.total_chunks,
            "processing_status": d.processing_status,
            "category": d.category,
            "category_confidence": d.category_confidence,
        }
        for d in docs
    ]


@router.get("/{doc_id}")
def get_document(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "doc_id": doc.doc_id,
        "file_name": doc.file_name,
        "processing_status": doc.processing_status,
        "total_pages": doc.total_pages,
        "total_chunks": doc.total_chunks,
        "category": doc.category,
    }


@router.delete("/{doc_id}")
def delete_document(doc_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    _vector_store.delete_document_chunks(doc_id)
    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)

    db.delete(doc)
    db.commit()
    return {"message": f"Document {doc_id} deleted."}


@router.post("/{doc_id}/reprocess")
def reprocess_document(doc_id: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.doc_id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    doc.processing_status = "PENDING"
    db.commit()

    from src.database.base import SessionLocal
    background_tasks.add_task(process_pdf_pipeline, doc_id, doc.file_path, doc.file_name, SessionLocal)

    return {"message": f"Reprocessing started for {doc_id}."}
