from typing import Dict, Any, List
import google.generativeai as genai

from config.settings import settings
from src.vector_store.manager import VectorStoreManager

MAX_CHARS_PER_DOC =4000
genai.configure(api_key=settings.gemini_api_key)

COMPARE_PROMPT = """Compare the following documents across: Methodologies,
Advantages/Disadvantages, Similarities, Differences, and Implementation Approaches.
Base your comparison ONLY on the content provided for each document below.

{documents_block}

Provide a structured comparison covering each dimension above.
"""

class DocumentComparator:
    def __init__(self, vector_store:VectorStoreManager):
        self.vector_store=vector_store
        self.model = genai.GenerativeModel(settings.llm_model)

    def compare(self,doc_ids: List[str],doc_names:Dict[str,str], topic:str="")->Dict[str,Any]:
        documents_block=""

        for doc_id in doc_ids:
            hits = self.vector_store.semantic_search(
                query=topic or "methodology approach conclusion",
                top_k=8,
                doc_ids=[doc_id],
            )
            content = "\n".join(h["text"] for h in hits)[:MAX_CHARS_PER_DOC]
            name = doc_names.get(doc_id, doc_id)
            documents_block += f"\n=== Document: {name} (doc_id={doc_id}) ===\n{content}\n"

        response = self.model.generate_content(COMPARE_PROMPT.format(documents_block=documents_block))


        return {"doc_ids": doc_ids, "comparison": response.text}