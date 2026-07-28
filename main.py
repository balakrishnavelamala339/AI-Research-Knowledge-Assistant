import logging
from fastapi import FastAPI

from src.database.base import init_db
from routes import document_routes, search_routes,analysis_routes,analytics_routes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ai_research_assistant")

app = FastAPI(
    title="AI Research & Knowledge Assistant",
    description="RAG-based document intelligence: semantic search, cited Q&A, "
                 "summarization, comparison, and TensorFlow-based classification.",
    version="1.0.0",
)


@app.on_event("startup")
def on_startup():
    logger.info("Initializing database...")
    init_db()
    logger.info("Startup complete.")

@app.get("/health", tags=["Health"])
def health_check():
    return {"status":"ok"}

app.include_router(document_routes.router)
app.include_router(search_routes.router)
app.include_router(analysis_routes.router)
app.include_router(analytics_routes.router)
