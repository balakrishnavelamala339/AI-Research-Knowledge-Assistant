from fastapi import APIRouter,Depends
from sqlalchemy.orm import Session

from src.database.base import get_db
from src.vector_store.manager import VectorStoreManager
from src.analytics.metrics import compute_system_stats

router =APIRouter(prefix="/analytics", tags=["Analytics"])

_vector_store=VectorStoreManager()

@router.get("/stats")
def get_system_stats(db:Session = Depends(get_db)):
    return compute_system_stats(db, _vector_store)