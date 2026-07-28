from typing import List,Optional

from fastapi import APIRouter,Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.database.models import ChatMessage,QueryLog,Document
from src.vector_store.manager import VectorStoreManager
from src.rag.qa_chain import RAGQuestionAnswering

router=APIRouter(prefix="/search", tags=["Search & Question Answering"])

_vector_store=VectorStoreManager()
_qa=RAGQuestionAnswering(_vector_store)

HISTORY_TURNS=5

class SemanticSearchRequest(BaseModel):
    query:str
    top_k: int =4
    doc_ids: Optional[List[str]]=None

class AskRequest(BaseModel):
    session_id:str
    question:str
    doc_ids:Optional[List[str]]=None

@router.post("/semantic")
def semantic_search(payload:SemanticSearchRequest):
    hits=_vector_store.semantic_search(payload.query,top_k=payload.top_k,doc_ids=payload.doc_ids)
    return{"query":playload.query,"result":hits}

def _build_history_string(db:Session, session_id:str) ->str:
    messages=(
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(HISTORY_TURNS*2)
        .all()
    )
    messages.reverse()
    return "\n".join(f"{m.role}:{m.content}" for m in messages)

@router.post("/ask")
def ask_question(payload:AskRequest, db: Session =Depends(get_db)):
    history = _build_history_string(db,playload.session_id)
    result =_qa.answer_question(payload.question,session_history=history,doc_ids=payload.doc_ids)

    db.add(ChatMessage(session_id=playload.session_id,role="user", content=payload.question))
    db.add(ChatMessage(session_id=playload.session_id,role="assistant", content=result["answer"]))

    referenced_ids=",".join({c["doc_id"] for c in result["citations"] if c.get("doc_id")})
    db.add(QueryLog(session_id=playload.session_id,question=playload.question, doc_ids_referenced=referenced_ids))
    db.commit()

    return result    